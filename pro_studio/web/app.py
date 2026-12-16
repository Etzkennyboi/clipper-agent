"""FastAPI Web Studio backend for Pro Studio."""
from __future__ import annotations

import asyncio
import json
import queue
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from pro_studio.config import detect_hardware, get_data_dir, get_llm_config
from pro_studio.graph import run_job
from pro_studio.media.lut_engine import discover_luts
from pro_studio.media.renderer import render_clip
from pro_studio.nodes.qa_critic import evaluate_clip
from pro_studio.state import ClipPlan, RenderOptions, WordToken

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Pro Studio Web API", version="0.1.0")

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


class RerenderRequest(BaseModel):
    start: Optional[float] = None
    end: Optional[float] = None
    hook: Optional[str] = None
    caption_style: Optional[str] = None
    layout: Optional[str] = None
    lut_name: Optional[str] = None
    lut_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    silence_cut: Optional[bool] = None
    beat_zoom: Optional[bool] = None
    audio_polish: Optional[bool] = None


class RenderSelectedRequest(BaseModel):
    clip_ids: list[str]
    overrides: dict[str, RerenderRequest] = Field(default_factory=dict)


def _load_job_record(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        active = _ACTIVE_JOBS.get(job_id)
        if active is not None:
            return {
                "job_id": job_id,
                "status": active["status"],
                "stage": active["stage"],
                "source": active["source"],
                "detected_mode": active.get("detected_mode"),
                "logs": list(active["logs"]),
                "clips": list(active.get("clips", [])),
                "error": active.get("error"),
            }

    job_dir = get_data_dir() / "jobs" / job_id
    summary_p = job_dir / "summary.json"
    if summary_p.is_file():
        data = json.loads(summary_p.read_text(encoding="utf-8"))
        data.setdefault("status", "completed")
        data.setdefault("stage", "completed")
        return data
    raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")


def _spawn_job(
    source: str,
    clips: int,
    content_mode: str,
    options: RenderOptions,
    srt_path: Optional[str] = None,
    analyze_only: bool = False,
    override_plan: Optional[list[dict[str, Any]]] = None,
    job_id: Optional[str] = None,
) -> dict[str, Any]:
    jid = job_id or uuid.uuid4().hex[:12]
    q: queue.Queue[dict[str, Any]] = queue.Queue()
    with _JOBS_LOCK:
        _ACTIVE_JOBS[jid] = {
            "job_id": jid,
            "status": "running",
            "stage": "intake",
            "source": source,
            "detected_mode": content_mode,
            "logs": [f"[job:{jid}] queued"],
            "clips": [],
            "error": None,
            "queue": q,
        }

    def _worker() -> None:
        def _on_event(node_name: str, payload: dict[str, Any]) -> None:
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS[jid]
                if payload.get("stage"):
                    rec["stage"] = payload["stage"]
                if payload.get("detected_mode"):
                    rec["detected_mode"] = payload["detected_mode"]
                new_logs = payload.get("logs") or []
                rec["logs"].extend(new_logs)
                if payload.get("results_by_id"):
                    res_list = list(payload["results_by_id"].values())
                    res_list.sort(key=lambda r: r.get("virality", {}).get("overall", 0), reverse=True)
                    rec["clips"] = res_list
                elif payload.get("clips") and not rec["clips"]:
                    rec["clips"] = list(payload["clips"])
                evt = {
                    "node": node_name,
                    "stage": rec["stage"],
                    "logs": new_logs,
                    "clips_count": len(rec["clips"]),
                }
            q.put(evt)

        try:
            summary = run_job(
                source,
                job_id=jid,
                clips=clips,
                content_mode=content_mode,
                options=options,
                srt_path=srt_path,
                override_plan=override_plan,
                analyze_only=analyze_only,
                on_event=_on_event,
            )
            final_status = summary.get("status", "planned" if analyze_only else "completed")
            final_stage = summary.get("stage", final_status)
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS[jid]
                rec["status"] = final_status
                rec["stage"] = final_stage
                rec["clips"] = summary.get("clips", rec["clips"])
                rec["detected_mode"] = summary.get("detected_mode", rec["detected_mode"])
            q.put({"node": "done", "stage": final_stage, "status": final_status})
        except Exception as exc:
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS[jid]
                rec["status"] = "failed"
                rec["stage"] = "failed"
                rec["error"] = str(exc)
                rec["logs"].append(f"[error] {exc}")
            q.put({"node": "error", "stage": "failed", "status": "failed", "error": str(exc)})

    threading.Thread(target=_worker, daemon=True).start()
    return _load_job_record(jid)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_p = STATIC_DIR / "index.html"
    return HTMLResponse(html_p.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    hw = detect_hardware()
    luts = discover_luts()
    llm = get_llm_config()
    return {
        "ok": True,
        "encoder": hw.encoder,
        "cuda_available": hw.cuda_available,
        "whisper_model": hw.whisper_model,
        "max_workers": hw.max_workers,
        "lut_count": len(luts),
        "llm": llm or {"provider": "zero-key-heuristic", "model": "builtin"},
    }


@app.get("/api/luts")
def list_luts() -> dict[str, Any]:
    return {
        "luts": [
            {"name": l.name, "pack": l.pack, "path": str(l.path)}
            for l in discover_luts()
        ]
    }


@app.post("/api/jobs")
async def create_job(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    source: Optional[str] = Form(default=None),
    clips: int = Form(default=3),
    mode: str = Form(default="auto"),
    caption_style: str = Form(default="bolt"),
    layout: str = Form(default="auto"),
    camera_mode: str = Form(default="tripod"),
    lut_name: Optional[str] = Form(default="slay-05-portrait"),
    lut_strength: float = Form(default=0.55),
    silence_cut: bool = Form(default=True),
    beat_zoom: bool = Form(default=True),
    audio_polish: bool = Form(default=True),
    broll: bool = Form(default=False),
    analyze_only: bool = Form(default=False),
) -> dict[str, Any]:
    ctype = (request.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        body = await request.json()
        source = body.get("source")
        clips = int(body.get("clips") or body.get("max_clips") or 10)
        mode = body.get("mode", "auto")
        caption_style = body.get("caption_style", "bolt")
        layout = body.get("layout", "auto")
        camera_mode = body.get("camera_mode", "tripod")
        lut_name = body.get("lut_name", "slay-05-portrait")
        lut_strength = float(body.get("lut_strength", 0.55))
        silence_cut = bool(body.get("silence_cut", True))
        beat_zoom = bool(body.get("beat_zoom", True))
        audio_polish = bool(body.get("audio_polish", True))
        broll = bool(body.get("broll", False))
        analyze_only = bool(body.get("analyze_only", False))

    if file is not None and file.filename:
        up_dir = get_data_dir() / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        dest = up_dir / f"{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
        with dest.open("wb") as fp:
            while chunk := await file.read(1024 * 1024):
                fp.write(chunk)
        source = str(dest)

    if not source or not source.strip():
        raise HTTPException(status_code=400, detail="Provide 'source' (YouTube URL or local path) or upload a video file.")

    opts = RenderOptions(
        caption_style=caption_style if caption_style in ("bolt", "hormozi", "minimal", "cinema") else "bolt",
        layout=layout if layout in ("auto", "fill", "split_podcast", "split_gaming", "blur_wide") else "auto",
        camera_mode=camera_mode if camera_mode in ("tripod", "gimbal", "opus_punch") else "tripod",
        lut_name=None if (not lut_name or lut_name.lower() == "none") else lut_name,
        lut_strength=max(0.0, min(1.0, lut_strength)),
        silence_cut=silence_cut,
        beat_zoom=beat_zoom,
        audio_polish=audio_polish,
        broll=broll,
    )
    return _spawn_job(source.strip(), max(1, min(20, clips)), mode, opts, analyze_only=analyze_only)


@app.post("/api/jobs/{job_id}/render")
def render_selected_clips(job_id: str, req: RenderSelectedRequest) -> dict[str, Any]:
    job_dir = get_data_dir() / "jobs" / job_id
    summary_p = job_dir / "summary.json"
    plan_p = job_dir / "plan.json"
    if not summary_p.is_file() or not plan_p.is_file():
        raise HTTPException(status_code=404, detail="Job plan not found.")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    plans = [ClipPlan(**c) for c in json.loads(plan_p.read_text(encoding="utf-8"))]
    wanted = set(req.clip_ids)
    selected: list[dict[str, Any]] = []
    for p in plans:
        if wanted and p.clip_id not in wanted:
            continue
        ov = req.overrides.get(p.clip_id)
        if ov:
            if ov.hook is not None:
                p.hook = ov.hook.strip()
            if ov.caption_style in ("bolt", "hormozi", "minimal", "cinema"):
                p.options.caption_style = ov.caption_style  # type: ignore[assignment]
            if ov.lut_name is not None:
                p.options.lut_name = None if ov.lut_name.lower() == "none" else ov.lut_name
            if ov.lut_strength is not None:
                p.options.lut_strength = ov.lut_strength
        selected.append(p.model_dump())

    if not selected:
        raise HTTPException(status_code=400, detail="No matching clip_ids selected.")

    source_video = str(summary["source"])
    raw_cand = job_dir / "raw" / "input.mp4"
    if raw_cand.is_file():
        source_video = str(raw_cand)

    return _spawn_job(
        source=source_video,
        clips=len(selected),
        content_mode=summary.get("detected_mode", "auto"),
        options=RenderOptions(),
        analyze_only=False,
        override_plan=selected,
        job_id=job_id,
    )


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    jobs: dict[str, dict[str, Any]] = {}
    jobs_root = get_data_dir() / "jobs"
    if jobs_root.is_dir():
        for sp in sorted(jobs_root.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            jid = sp.parent.name
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
                jobs[jid] = {
                    "job_id": jid,
                    "status": "completed",
                    "stage": "completed",
                    "source": data.get("source"),
                    "detected_mode": data.get("detected_mode"),
                    "clips_count": len(data.get("clips", [])),
                }
            except Exception:
                continue

    with _JOBS_LOCK:
        for jid, rec in _ACTIVE_JOBS.items():
            jobs[jid] = {
                "job_id": jid,
                "status": rec["status"],
                "stage": rec["stage"],
                "source": rec["source"],
                "detected_mode": rec.get("detected_mode"),
                "clips_count": len(rec.get("clips", [])),
            }
    return {"jobs": list(jobs.values())}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return _load_job_record(job_id)


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    async def _gen():
        with _JOBS_LOCK:
            rec = _ACTIVE_JOBS.get(job_id)
        if rec is None:
            data = _load_job_record(job_id)
            yield f"data: {json.dumps({'node': 'done', 'stage': data.get('stage', 'completed'), 'status': data.get('status', 'completed'), 'logs': data.get('logs', [])})}\n\n"
            return

        q: queue.Queue = rec["queue"]
        while True:
            try:
                evt = q.get_nowait()
                yield f"data: {json.dumps(evt)}\n\n"
                if evt.get("status") in ("completed", "failed", "planned"):
                    break
            except queue.Empty:
                if rec["status"] in ("completed", "failed", "planned"):
                    yield f"data: {json.dumps({'node': 'done', 'stage': rec['stage'], 'status': rec['status']})}\n\n"
                    break
                yield ": keepalive\n\n"
                await asyncio.sleep(2.0)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/jobs/{job_id}/clips/{clip_id}/rerender")
def rerender_clip(job_id: str, clip_id: str, req: RerenderRequest) -> dict[str, Any]:
    job_dir = get_data_dir() / "jobs" / job_id
    summary_p = job_dir / "summary.json"
    plan_p = job_dir / "plan.json"
    words_p = job_dir / "words.json"
    if not summary_p.is_file() or not plan_p.is_file() or not words_p.is_file():
        raise HTTPException(status_code=404, detail="Job artifacts missing or job still running.")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    plans = [ClipPlan(**c) for c in json.loads(plan_p.read_text(encoding="utf-8"))]
    target_plan = next((p for p in plans if p.clip_id == clip_id), None)
    if target_plan is None:
        raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")

    if req.start is not None:
        target_plan.start = max(0.0, float(req.start))
    if req.end is not None and req.end > target_plan.start + 1.0:
        target_plan.end = float(req.end)
    if req.hook is not None:
        target_plan.hook = req.hook.strip()

    opts = target_plan.options
    if req.caption_style in ("bolt", "hormozi", "minimal", "cinema"):
        opts.caption_style = req.caption_style  # type: ignore[assignment]
    if req.layout in ("auto", "fill", "split_podcast", "split_gaming", "blur_wide"):
        opts.layout = req.layout  # type: ignore[assignment]
    if req.lut_name is not None:
        opts.lut_name = None if req.lut_name.lower() == "none" else req.lut_name
    if req.lut_strength is not None:
        opts.lut_strength = req.lut_strength
    if req.silence_cut is not None:
        opts.silence_cut = req.silence_cut
    if req.beat_zoom is not None:
        opts.beat_zoom = req.beat_zoom
    if req.audio_polish is not None:
        opts.audio_polish = req.audio_polish

    source_video = Path(summary["source"])
    raw_candidate = job_dir / "raw" / "input.mp4"
    if raw_candidate.is_file():
        source_video = raw_candidate

    words = [WordToken(**w) for w in json.loads(words_p.read_text(encoding="utf-8"))]
    out_dir = job_dir / "clips"
    res = render_clip(
        source_video=source_video,
        clip=target_plan,
        all_words=words,
        out_dir=out_dir,
        content_mode=summary.get("detected_mode", "podcast"),
        retries=0,
    )
    res.qa = evaluate_clip(res, out_dir)

    plan_p.write_text(json.dumps([p.model_dump() for p in plans], indent=2, ensure_ascii=False), encoding="utf-8")
    new_clips = [c for c in summary.get("clips", []) if c.get("clip_id") != clip_id]
    new_clips.append(res.model_dump())
    new_clips.sort(key=lambda r: r.get("virality", {}).get("overall", 0), reverse=True)
    summary["clips"] = new_clips
    summary_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with _JOBS_LOCK:
        if job_id in _ACTIVE_JOBS:
            _ACTIVE_JOBS[job_id]["clips"] = new_clips

    return {"ok": True, "clip": res.model_dump()}


def _clip_file(job_id: str, clip_id: str, kind: str) -> Path:
    data = _load_job_record(job_id)
    clip = next((c for c in data.get("clips", []) if c.get("clip_id") == clip_id), None)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found")
    key = {"video": "video_path", "kit": "kit_path", "sheet": "sheet_path", "cover": "cover_path"}[kind]
    p = Path(clip.get(key) or "")
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Missing {kind} file")
    return p


@app.get("/api/jobs/{job_id}/clips/{clip_id}/video")
def get_clip_video(job_id: str, clip_id: str) -> FileResponse:
    p = _clip_file(job_id, clip_id, "video")
    return FileResponse(p, media_type="video/mp4", filename=p.name)


@app.get("/api/jobs/{job_id}/clips/{clip_id}/kit")
def get_clip_kit(job_id: str, clip_id: str) -> FileResponse:
    p = _clip_file(job_id, clip_id, "kit")
    return FileResponse(p, media_type="application/zip", filename=p.name)


@app.get("/api/jobs/{job_id}/clips/{clip_id}/sheet")
def get_clip_sheet(job_id: str, clip_id: str) -> FileResponse:
    p = _clip_file(job_id, clip_id, "sheet")
    return FileResponse(p, media_type="image/jpeg", filename=p.name)


@app.get("/api/jobs/{job_id}/clips/{clip_id}/cover")
def get_clip_cover(job_id: str, clip_id: str) -> FileResponse:
    p = _clip_file(job_id, clip_id, "cover")
    return FileResponse(p, media_type="image/jpeg", filename=p.name)
