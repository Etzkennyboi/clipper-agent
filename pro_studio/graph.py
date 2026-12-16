"""LangGraph StateGraph + Send() swarm + SqliteSaver checkpointer + max-2-retry QA loop."""
from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from pro_studio.config import detect_hardware, get_data_dir
from pro_studio.media.renderer import render_clip
from pro_studio.nodes.director import run_director
from pro_studio.nodes.intake import download_youtube_section, is_youtube_url, run_intake
from pro_studio.nodes.qa_critic import evaluate_clip
from pro_studio.nodes.transcribe import run_transcribe
from pro_studio.state import ClipPlan, ClipResult, JobState, RenderOptions, WordToken

_SEM_LOCK = threading.Lock()
_SEMAPHORES: dict[int, threading.Semaphore] = {}


def _get_semaphore(limit: int) -> threading.Semaphore:
    with _SEM_LOCK:
        if limit not in _SEMAPHORES:
            _SEMAPHORES[limit] = threading.Semaphore(limit)
        return _SEMAPHORES[limit]


def clip_worker_node(
    payload: dict[str, Any],
    render_fn: Callable[..., ClipResult] = render_clip,
) -> dict[str, Any]:
    hw = detect_hardware()
    sem = _get_semaphore(hw.max_workers)
    clip = ClipPlan(**payload["clip"])
    words = [WordToken(**w) for w in payload["words"]]
    out_dir = Path(payload["job_dir"]) / "clips"
    retries = int(payload.get("retries", 0))

    source_video = Path(payload["video_path"])
    render_clip_obj = clip
    render_words = words

    if payload.get("is_audio_only") and is_youtube_url(payload.get("source", "")):
        sec_path = out_dir / f"{clip.clip_id}_src1080.mp4"
        sec_meta = out_dir / f"{clip.clip_id}_src1080.offset"
        if sec_path.is_file() and sec_meta.is_file():
            sec_offset = float(sec_meta.read_text(encoding="utf-8").strip())
        else:
            sec_path, sec_offset = download_youtube_section(
                payload["source"], clip.start, clip.end, sec_path, pad_sec=2.0
            )
            sec_meta.write_text(f"{sec_offset:.3f}", encoding="utf-8")
        source_video = sec_path
        render_clip_obj = clip.model_copy(
            update={
                "start": max(0.0, round(clip.start - sec_offset, 3)),
                "end": max(0.5, round(clip.end - sec_offset, 3)),
            }
        )
        render_words = [
            WordToken(
                start=max(0.0, round(w.start - sec_offset, 3)),
                end=max(0.01, round(w.end - sec_offset, 3)),
                text=w.text,
            )
            for w in words
            if w.end > sec_offset and w.start < (clip.end + 2.5)
        ]

    with sem:
        res = render_fn(
            source_video=source_video,
            clip=render_clip_obj,
            all_words=render_words,
            out_dir=out_dir,
            content_mode=payload.get("detected_mode", "podcast"),
            retries=retries,
        )
    return {
        "worker_outputs": [res.model_dump()],
        "logs": [f"[swarm:{clip.clip_id}] rendered in {res.elapsed_sec}s (retry={retries})"],
    }


def _fanout_all_clips(state: JobState) -> Any:
    if state.get("analyze_only"):
        return "finalize"
    sends: list[Send] = []
    retries_map = state.get("retries_by_id") or {}
    for c in state.get("clips", []):
        sends.append(
            Send(
                "clip_worker",
                {
                    "clip": c,
                    "source": state["source"],
                    "is_audio_only": bool(state.get("is_audio_only", False)),
                    "video_path": state["video_path"],
                    "words": state["words"],
                    "job_dir": state["job_dir"],
                    "detected_mode": state.get("detected_mode", "podcast"),
                    "retries": retries_map.get(c["clip_id"], 0),
                },
            )
        )
    return sends


def qa_review_node(
    state: JobState,
    eval_fn: Callable[[ClipResult, Path], Any] = evaluate_clip,
) -> dict[str, Any]:
    out_dir = Path(state["job_dir"]) / "clips"
    results_by_id = dict(state.get("results_by_id") or {})
    for item in state.get("worker_outputs", []):
        cid = item["clip_id"]
        # Keep the latest output (highest retry count) per clip_id
        prev = results_by_id.get(cid)
        if prev is None or int(item.get("retries", 0)) >= int(prev.get("retries", 0)):
            results_by_id[cid] = item

    retries_by_id = dict(state.get("retries_by_id") or {})
    qa_verdicts = dict(state.get("qa_verdicts") or {})
    clips = [dict(c) for c in state.get("clips", [])]
    logs: list[str] = []

    for c in clips:
        cid = c["clip_id"]
        res_dict = results_by_id.get(cid)
        if not res_dict:
            continue
        # Skip re-evaluating clips that already passed in an earlier round
        prev_v = qa_verdicts.get(cid)
        if prev_v and prev_v.get("passed") and int(res_dict.get("retries", 0)) == retries_by_id.get(cid, 0):
            continue

        res_obj = ClipResult(**res_dict)
        verdict = eval_fn(res_obj, out_dir)
        res_obj.qa = verdict
        results_by_id[cid] = res_obj.model_dump()
        qa_verdicts[cid] = verdict.model_dump()

        cur_retries = retries_by_id.get(cid, 0)
        if not verdict.passed and cur_retries < 2:
            opts = dict(c.get("options") or RenderOptions().model_dump())
            opts.update(verdict.patch)
            c["options"] = opts
            retries_by_id[cid] = cur_retries + 1
            logs.append(f"[qa:{cid}] FAIL ({', '.join(verdict.issues)}) -> scheduling retry {cur_retries + 1}/2")
        elif not verdict.passed:
            logs.append(f"[qa:{cid}] FAIL at max retries (2): {', '.join(verdict.issues)}")
        else:
            logs.append(f"[qa:{cid}] PASS {verdict.metrics}")

    return {
        "clips": clips,
        "results_by_id": results_by_id,
        "retries_by_id": retries_by_id,
        "qa_verdicts": qa_verdicts,
        "stage": "qa_review",
        "logs": logs,
    }


def _route_after_qa(state: JobState) -> Any:
    qa_verdicts = state.get("qa_verdicts") or {}
    retries_by_id = state.get("retries_by_id") or {}
    results_by_id = state.get("results_by_id") or {}
    sends: list[Send] = []

    for c in state.get("clips", []):
        cid = c["clip_id"]
        v = qa_verdicts.get(cid) or {}
        r_count = retries_by_id.get(cid, 0)
        last_res_retry = int((results_by_id.get(cid) or {}).get("retries", -1))
        if not v.get("passed", False) and r_count > last_res_retry and r_count <= 2:
            sends.append(
                Send(
                    "clip_worker",
                    {
                        "clip": c,
                        "source": state["source"],
                        "is_audio_only": bool(state.get("is_audio_only", False)),
                        "video_path": state["video_path"],
                        "words": state["words"],
                        "job_dir": state["job_dir"],
                        "detected_mode": state.get("detected_mode", "podcast"),
                        "retries": r_count,
                    },
                )
            )
    return sends if sends else "finalize"


def finalize_node(state: JobState) -> dict[str, Any]:
    job_dir = Path(state["job_dir"])
    if state.get("analyze_only") and not (state.get("results_by_id") or {}):
        planned = list(state.get("clips") or [])
        planned.sort(key=lambda r: r.get("virality", {}).get("overall", 0), reverse=True)
        summary = {
            "job_id": state["job_id"],
            "source": state["source"],
            "detected_mode": state.get("detected_mode"),
            "status": "planned",
            "stage": "planned",
            "clips": planned,
            "logs": state.get("logs", []),
        }
        (job_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "stage": "planned",
            "logs": [f"[finalize] draft plan ready ({len(planned)} clips awaiting render)"],
        }

    results = list((state.get("results_by_id") or {}).values())
    results.sort(key=lambda r: r.get("virality", {}).get("overall", 0), reverse=True)
    summary = {
        "job_id": state["job_id"],
        "source": state["source"],
        "detected_mode": state.get("detected_mode"),
        "status": "completed",
        "stage": "completed",
        "clips": results,
        "logs": state.get("logs", []),
    }
    (job_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "stage": "completed",
        "logs": [f"[finalize] {len(results)} clips ready in {job_dir / 'clips'}"],
    }


def build_graph(
    checkpointer: Any = None,
    *,
    intake_fn: Callable[[JobState], dict[str, Any]] = run_intake,
    transcribe_fn: Callable[[JobState], dict[str, Any]] = run_transcribe,
    director_fn: Callable[[JobState], dict[str, Any]] = run_director,
    render_fn: Callable[..., ClipResult] = render_clip,
    eval_fn: Callable[[ClipResult, Path], Any] = evaluate_clip,
):
    builder = StateGraph(JobState)
    builder.add_node("intake", intake_fn)
    builder.add_node("transcribe", transcribe_fn)
    builder.add_node("director", director_fn)
    builder.add_node("clip_worker", lambda p: clip_worker_node(p, render_fn=render_fn))
    builder.add_node("qa_review", lambda s: qa_review_node(s, eval_fn=eval_fn))
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "transcribe")
    builder.add_edge("transcribe", "director")
    builder.add_conditional_edges("director", _fanout_all_clips, ["clip_worker", "finalize"])
    builder.add_edge("clip_worker", "qa_review")
    builder.add_conditional_edges("qa_review", _route_after_qa, ["clip_worker", "finalize"])
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)


def run_job(
    source: str,
    *,
    job_id: Optional[str] = None,
    clips: int = 3,
    content_mode: str = "auto",
    options: Optional[RenderOptions] = None,
    srt_path: Optional[str] = None,
    override_plan: Optional[list[dict[str, Any]]] = None,
    analyze_only: bool = False,
    on_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    jid = job_id or uuid.uuid4().hex[:12]
    data_dir = get_data_dir()
    job_dir = data_dir / "jobs" / jid
    job_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "checkpoints.sqlite"

    initial: JobState = {
        "job_id": jid,
        "source": source,
        "content_mode": content_mode,
        "requested_clips": clips,
        "default_options": (options or RenderOptions()).model_dump(),
        "override_plan": override_plan,
        "analyze_only": analyze_only,
        "job_dir": str(job_dir),
        "srt_path": srt_path,
        "worker_outputs": [],
        "results_by_id": {},
        "retries_by_id": {},
        "qa_verdicts": {},
        "stage": "intake",
        "logs": [f"[job:{jid}] started source={source}"],
    }

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_graph(checkpointer=cp)
        cfg = {"configurable": {"thread_id": jid}, "recursion_limit": 40}
        for update in graph.stream(initial, config=cfg, stream_mode="updates"):
            if on_event:
                for node_name, node_val in update.items():
                    on_event(node_name, node_val)

    summary_p = job_dir / "summary.json"
    if summary_p.is_file():
        return json.loads(summary_p.read_text(encoding="utf-8"))
    return {"job_id": jid, "clips": []}
