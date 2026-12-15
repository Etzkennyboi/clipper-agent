"""Director agent: LLM structured clip picker + zero-key heuristic Virality Scorer (0-100)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from pro_studio.config import get_llm_config
from pro_studio.state import ClipPlan, JobState, RenderOptions, ViralityScore, WordToken

HOOK_CUES = (
    "secret", "mistake", "never", "always", "truth", "why", "how", "stop",
    "hack", "lost", "shortcut", "shortcuts", "rule", "lesson", "nobody",
    "percent", "dollar", "dollars", "million", "problem", "reality",
)
_LEADING_FILLERS = frozenset({
    "um", "uh", "yeah", "yes", "so", "like", "well", "and", "but", "okay", "ok", "right", "actually",
})


def _trim_leading_filler(sent_words: list[WordToken]) -> float:
    """Strip dead lead-in filler words ('Um', 'Yeah', 'So') so frame 0.0s hits on the hook."""
    if not sent_words:
        return 0.0
    idx = 0
    max_trim = min(3, len(sent_words) - 1)
    while idx < max_trim:
        clean = re.sub(r"[^a-zA-Z]", "", sent_words[idx].text).lower()
        if clean in _LEADING_FILLERS:
            idx += 1
        else:
            break
    return sent_words[idx].start


def _window_heatmap_score(start: float, end: float, heatmap: list[dict[str, Any]]) -> float:
    if not heatmap:
        return 0.0
    vals = [float(h.get("value", 0.0)) for h in heatmap if float(h.get("end", 0.0)) >= start and float(h.get("start", 0.0)) <= end]
    return max(vals) if vals else 0.0


def _window_audio_peak(start: float, end: float, audio_peaks: list[dict[str, Any]]) -> float:
    if not audio_peaks:
        return 0.0
    vals = [float(p.get("energy", 0.0)) for p in audio_peaks if start <= float(p.get("time", -1.0)) <= end]
    return max(vals) if vals else 0.0


def _export_director_packet(
    job_dir: Path,
    sents: list[dict[str, Any]],
    duration: float,
    heatmap: list[dict[str, Any]],
    chapters: list[dict[str, Any]],
    audio_peaks: list[dict[str, Any]],
) -> Path:
    """Write compact numbered-sentence packet so an external/chat LLM can pick exact viral arcs."""
    top_hm = sorted(heatmap, key=lambda h: float(h.get("value", 0.0)), reverse=True)[:10]
    packet_sents = []
    for idx, s in enumerate(sents, start=1):
        hm = round(_window_heatmap_score(s["start"], s["end"], heatmap), 3)
        rms = round(_window_audio_peak(s["start"], s["end"], audio_peaks), 3)
        entry: dict[str, Any] = {
            "sid": f"S{idx:04d}",
            "start": round(s["start"], 2),
            "end": round(s["end"], 2),
            "text": s["text"],
        }
        if hm >= 0.45:
            entry["hm"] = hm
        if rms >= 0.85:
            entry["rms"] = rms
        packet_sents.append(entry)

    packet = {
        "duration_sec": round(duration, 2),
        "sentence_count": len(packet_sents),
        "chapters": chapters,
        "top_heatmap_peaks": top_hm,
        "top_audio_peaks": audio_peaks,
        "sentences": packet_sents,
    }
    dst = job_dir / "director_packet.json"
    dst.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


def _split_sentences(words: list[WordToken]) -> list[dict[str, Any]]:
    sentences: list[dict[str, Any]] = []
    cur: list[WordToken] = []
    for w in words:
        cur.append(w)
        if w.text.endswith((".", "?", "!")) or len(cur) >= 35:
            sentences.append(
                {
                    "start": cur[0].start,
                    "end": cur[-1].end,
                    "text": " ".join(t.text for t in cur),
                    "words": cur,
                }
            )
            cur = []
    if cur:
        sentences.append({"start": cur[0].start, "end": cur[-1].end, "text": " ".join(t.text for t in cur), "words": cur})
    return sentences


def _text_similarity(a: str, b: str) -> float:
    """Word 3-gram Jaccard similarity to reject repeated clips in compilations."""
    ta = re.findall(r"[a-z0-9']+", a.lower())
    tb = re.findall(r"[a-z0-9']+", b.lower())
    if len(ta) < 3 or len(tb) < 3:
        return 0.0
    ga = {tuple(ta[i : i + 3]) for i in range(len(ta) - 2)}
    gb = {tuple(tb[i : i + 3]) for i in range(len(tb) - 2)}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / float(len(ga | gb))


def _clean_hook(text: str, max_chars: int = 48) -> str:
    """Whole-word Title-Case hook with zero mid-word '...' truncation."""
    words = [w.strip(".,;:!?\"'") for w in text.split() if w.strip(".,;:!?\"'")]
    picked: list[str] = []
    cur_len = 0
    for w in words[:9]:
        add = len(w) + (1 if picked else 0)
        if picked and cur_len + add > max_chars:
            break
        picked.append(w)
        cur_len += add
    return " ".join(picked).title()


def _heuristic_director(
    words: list[WordToken],
    duration: float,
    requested_clips: int,
    default_opts: RenderOptions,
    heatmap: list[dict[str, Any]] | None = None,
    audio_peaks: list[dict[str, Any]] | None = None,
) -> list[ClipPlan]:
    """Deterministic zero-API-key Virality Scorer fusing heatmap, audio RMS peaks, and filler trimming."""
    heatmap = heatmap or []
    audio_peaks = audio_peaks or []
    if not words:
        end_t = min(duration, 45.0) if duration > 0 else 30.0
        return [
            ClipPlan(
                clip_id="clip_01",
                title="Highlight Moment 1",
                hook="Watch This Moment",
                start=0.0,
                end=round(end_t, 2),
                virality=ViralityScore(overall=72, hook=70, flow=75, payoff=70, completeness=73, rationale="Fallback window"),
                options=default_opts,
            )
        ]

    sents = _split_sentences(words)
    candidates: list[tuple[int, float, float, str, ViralityScore]] = []
    i = 0
    while i < len(sents):
        s0 = _trim_leading_filler(sents[i]["words"])
        j = i
        chunk_texts: list[str] = []
        while j < len(sents) and (sents[j]["end"] - s0) < 52.0:
            chunk_texts.append(sents[j]["text"])
            if (sents[j]["end"] - s0) >= 34.0:
                break
            j += 1
        end_t = min(duration, sents[min(j, len(sents) - 1)]["end"] + 0.25)
        start_t = max(0.0, s0 - 0.08)
        dur = end_t - start_t
        if dur >= 22.0 or len(sents) <= 4:
            full = " ".join(chunk_texts)
            lower = full.lower()
            cue_hits = sum(1 for c in HOOK_CUES if re.search(rf"\b{c}\b", lower))
            has_q = "?" in sents[i]["text"]
            w_count = len(full.split())
            wpm = (w_count / max(1.0, dur)) * 60.0
            hm_val = _window_heatmap_score(start_t, end_t, heatmap)
            rms_val = _window_audio_peak(start_t, end_t, audio_peaks)
            hm_boost = int(round(hm_val * 14))
            rms_boost = 6 if rms_val >= 0.95 else (3 if rms_val >= 0.8 else 0)

            hook_sc = min(99, 60 + cue_hits * 6 + (8 if has_q else 0) + hm_boost)
            flow_sc = min(97, 65 + (15 if 120 <= wpm <= 195 else 5) + rms_boost)
            payoff_sc = min(98, 62 + cue_hits * 5 + (10 if sents[min(j, len(sents) - 1)]["text"].endswith((".", "!")) else 0) + rms_boost)
            comp_sc = 94 if sents[min(j, len(sents) - 1)]["text"].endswith((".", "?", "!")) else 74
            overall = int(round(0.32 * hook_sc + 0.23 * flow_sc + 0.25 * payoff_sc + 0.20 * comp_sc))

            sig_parts = [f"{w_count} words ({wpm:.0f} WPM)", f"{cue_hits} cues"]
            if hm_val > 0.0:
                sig_parts.append(f"heatmap={hm_val:.2f}")
            if rms_val > 0.0:
                sig_parts.append(f"rms={rms_val:.2f}")
            vs = ViralityScore(
                overall=overall,
                hook=hook_sc,
                flow=flow_sc,
                payoff=payoff_sc,
                completeness=comp_sc,
                rationale=", ".join(sig_parts),
            )
            candidates.append((overall, round(start_t, 3), round(end_t, 3), full, vs))
        i = max(i + 1, j)

    # Non-overlapping AND text-deduplicated greedy selection by highest overall virality score
    candidates.sort(key=lambda x: x[0], reverse=True)
    picked: list[tuple[int, float, float, str, ViralityScore]] = []
    for cand in candidates:
        _, s, e, txt, _ = cand
        time_ok = all(e <= ps or s >= pe for _, ps, pe, _, _ in picked)
        text_ok = all(_text_similarity(txt, ptxt) < 0.45 for _, _, _, ptxt, _ in picked)
        if time_ok and text_ok:
            picked.append(cand)
        if len(picked) >= requested_clips:
            break

    if not picked:
        end_t = min(duration, words[-1].end + 0.2)
        picked.append(
            (75, max(0.0, words[0].start - 0.1), round(end_t, 3), " ".join(w.text for w in words),
             ViralityScore(overall=75, hook=75, flow=75, payoff=75, completeness=80, rationale="Single-clip fallback"))
        )

    picked.sort(key=lambda x: x[1])
    plans: list[ClipPlan] = []
    for idx, (_, s, e, txt, vs) in enumerate(picked, start=1):
        hook = _clean_hook(txt, max_chars=48)
        plans.append(
            ClipPlan(
                clip_id=f"clip_{idx:02d}",
                title=f"Clip {idx}: {hook}",
                hook=hook,
                caption=txt[:220],
                tags=["shorts", "podcast", "highlights"],
                start=s,
                end=e,
                virality=vs,
                options=default_opts,
            )
        )
    return plans


def _llm_director(
    words: list[WordToken],
    duration: float,
    requested_clips: int,
    default_opts: RenderOptions,
    llm_cfg: dict[str, str],
) -> list[ClipPlan] | None:
    """Optional Cloud LLM Director (Gemini or OpenAI) returning Virality-scored sentence windows."""
    sents = _split_sentences(words)
    compact = "\n".join(f"[{s['start']:.2f}-{s['end']:.2f}] {s['text']}" for s in sents[:220])
    prompt = (
        f"You are an expert viral Shorts editor (like OpusClip). Pick the {requested_clips} strongest standalone clips "
        f"(22-55s each, exact start/end from the brackets, NEVER cut mid-sentence). "
        f"Return STRICT JSON: {{\"clips\": [{{\"title\": str, \"hook\": str (<=55 chars), \"caption\": str, "
        f"\"tags\": [str], \"broll_keyword\": str|null, \"start\": float, \"end\": float, "
        f"\"virality\": {{\"overall\": int, \"hook\": int, \"flow\": int, \"payoff\": int, \"completeness\": int, \"rationale\": str}}}}]}}.\n\n"
        f"Transcript (duration {duration:.1f}s):\n{compact}"
    )

    try:
        import httpx

        raw_json: str | None = None
        if llm_cfg["provider"] == "gemini":
            key = os.environ["GEMINI_API_KEY"]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{llm_cfg['model']}:generateContent"
            r = httpx.post(
                url,
                params={"key": key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                },
                timeout=45.0,
            )
            r.raise_for_status()
            raw_json = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        elif llm_cfg["provider"] == "openai":
            key = os.environ["OPENAI_API_KEY"]
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": llm_cfg["model"],
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=45.0,
            )
            r.raise_for_status()
            raw_json = r.json()["choices"][0]["message"]["content"]

        if not raw_json:
            return None
        parsed = json.loads(raw_json)
        plans: list[ClipPlan] = []
        for idx, item in enumerate(parsed.get("clips", [])[:requested_clips], start=1):
            s = max(0.0, float(item["start"]))
            e = min(duration, float(item["end"]))
            if e - s < 8.0:
                continue
            v = item.get("virality", {})
            plans.append(
                ClipPlan(
                    clip_id=f"clip_{idx:02d}",
                    title=str(item.get("title") or f"Clip {idx}")[:120],
                    hook=str(item.get("hook") or "")[:90],
                    caption=str(item.get("caption") or "")[:400],
                    tags=list(item.get("tags") or [])[:8],
                    broll_keyword=item.get("broll_keyword"),
                    start=round(s, 3),
                    end=round(e, 3),
                    virality=ViralityScore(
                        overall=int(v.get("overall", 80)),
                        hook=int(v.get("hook", 80)),
                        flow=int(v.get("flow", 80)),
                        payoff=int(v.get("payoff", 80)),
                        completeness=int(v.get("completeness", 85)),
                        rationale=str(v.get("rationale", "LLM Director")),
                    ),
                    options=default_opts,
                )
            )
        return plans or None
    except Exception:
        return None


def run_director(state: JobState) -> dict[str, Any]:
    words = [WordToken(**w) for w in state.get("words", [])]
    duration = float(state.get("video_meta", {}).get("duration") or 0.0)
    requested = int(state.get("requested_clips") or 3)
    default_opts = RenderOptions(**(state.get("default_options") or {}))
    heatmap = list(state.get("heatmap") or [])
    chapters = list(state.get("chapters") or [])
    audio_peaks = list(state.get("audio_peaks") or [])

    job_dir = Path(state["job_dir"])
    sents = _split_sentences(words) if words else []
    _export_director_packet(job_dir, sents, duration, heatmap, chapters, audio_peaks)

    override = state.get("override_plan")
    if override:
        plans = [ClipPlan(**p) for p in override]
        mode_lbl = "curated LLM plan"
    else:
        llm_cfg = get_llm_config()
        plans = _llm_director(words, duration, requested, default_opts, llm_cfg) if llm_cfg else None
        used_llm = plans is not None
        if plans is None:
            plans = _heuristic_director(
                words, duration, requested, default_opts, heatmap=heatmap, audio_peaks=audio_peaks
            )
        mode_lbl = f"LLM ({llm_cfg['provider']})" if used_llm and llm_cfg else "signal-fusion Virality Scorer"

    serialized = [p.model_dump() for p in plans]
    (job_dir / "plan.json").write_text(json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "clips": serialized,
        "stage": "render_swarm",
        "logs": [
            f"[director] {mode_lbl} planned {len(serialized)} clips "
            f"(top score={max(p.virality.overall for p in plans)}, packet=director_packet.json)"
        ],
    }
