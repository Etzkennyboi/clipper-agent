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


def _resolve_llm_clips(
    raw_items: list[dict[str, Any]],
    sents: list[dict[str, Any]],
    duration: float,
    requested_clips: int,
    default_opts: RenderOptions,
    min_score: int = 80,
) -> list[ClipPlan]:
    """Deterministically resolve LLM start_sid/end_sid, deduplicate overlaps, and enforce quality gate."""
    sid_map = {f"S{idx:04d}": s for idx, s in enumerate(sents, start=1)}
    candidates: list[ClipPlan] = []
    for idx, item in enumerate(raw_items[:requested_clips], start=1):
        s_sid = str(item.get("start_sid") or "").strip().upper()
        e_sid = str(item.get("end_sid") or "").strip().upper()
        if s_sid in sid_map and e_sid in sid_map:
            s_sent = sid_map[s_sid]
            e_sent = sid_map[e_sid]
            s = max(0.0, _trim_leading_filler(s_sent["words"]) - 0.08)
            e = min(duration, float(e_sent["end"]) + 0.25)
        elif "start" in item and "end" in item:
            s = max(0.0, float(item["start"]))
            e = min(duration, float(item["end"]))
        else:
            continue
        if e - s < 12.0 or e - s > 90.0:
            continue
        # Reject overlapping clips
        if any(not (e <= prev.start or s >= prev.end) for prev in candidates):
            continue
        v = item.get("virality", {})
        overall = max(0, min(100, int(v.get("overall", 85))))
        candidates.append(
            ClipPlan(
                clip_id=f"clip_{len(candidates) + 1:02d}",
                title=str(item.get("title") or f"Clip {idx}")[:120],
                hook=str(item.get("hook") or "")[:90],
                caption=str(item.get("caption") or "")[:400],
                tags=list(item.get("tags") or [])[:8],
                broll_keyword=item.get("broll_keyword"),
                start=round(s, 3),
                end=round(e, 3),
                virality=ViralityScore(
                    overall=overall,
                    hook=max(0, min(100, int(v.get("hook", 85)))),
                    flow=max(0, min(100, int(v.get("flow", 85)))),
                    payoff=max(0, min(100, int(v.get("payoff", 85)))),
                    completeness=max(0, min(100, int(v.get("completeness", 85)))),
                    rationale=str(v.get("rationale", "LLM Director")),
                ),
                options=default_opts,
            )
        )
    if not candidates:
        return []
    # Enforce quality-only gate (keep clips >= min_score; always keep at least top 1 if all < min_score)
    high_q = [c for c in candidates if c.virality.overall >= min_score]
    if not high_q:
        high_q = [max(candidates, key=lambda c: c.virality.overall)]
    high_q.sort(key=lambda c: c.virality.overall, reverse=True)
    for i, c in enumerate(high_q, start=1):
        c.clip_id = f"clip_{i:02d}"
    return high_q


def _llm_director(
    words: list[WordToken],
    duration: float,
    requested_clips: int,
    default_opts: RenderOptions,
    llm_cfg: dict[str, str],
    heatmap: list[dict[str, Any]] | None = None,
    chapters: list[dict[str, Any]] | None = None,
    audio_peaks: list[dict[str, Any]] | None = None,
    err_out: list[str] | None = None,
) -> list[ClipPlan] | None:
    """Full-transcript signal-fused Cloud LLM Director (Gemini 2.5 Flash / Groq / OpenAI)."""
    sents = _split_sentences(words)
    if not sents:
        return None
    heatmap = heatmap or []
    chapters = chapters or []
    audio_peaks = audio_peaks or []

    # Gemini 2.5 Flash has 1M context (entire 3hr podcast); Groq/OpenAI fit cleanly in ~5k tokens
    # by prioritizing [REPLAY] heatmap + [PEAK] audio windows across the whole timeline
    scored_sents: list[tuple[int, dict[str, Any], float, float]] = []
    for idx, s in enumerate(sents, start=1):
        hm = _window_heatmap_score(s["start"], s["end"], heatmap)
        rms = _window_audio_peak(s["start"], s["end"], audio_peaks)
        scored_sents.append((idx, s, hm, rms))

    if llm_cfg["provider"] == "gemini":
        chosen = scored_sents[:2800]
    else:
        max_sents = 220 if llm_cfg["provider"] == "groq" else 450
        if len(scored_sents) <= max_sents:
            chosen = scored_sents
        else:
            # Keep contiguous 10-sentence story windows around top heatmap/audio peaks across the full video
            keep_ids: set[int] = set()
            ranked = sorted(scored_sents, key=lambda x: (x[2] * 2.0 + x[3]), reverse=True)
            for idx, _, _, _ in ranked:
                if len(keep_ids) >= max_sents:
                    break
                for k in range(max(1, idx - 4), min(len(scored_sents), idx + 6) + 1):
                    keep_ids.add(k)
            chosen = [row for row in scored_sents if row[0] in keep_ids][:max_sents]

    lines: list[str] = []
    for idx, s, hm, rms in chosen:
        tags = ""
        if hm >= 0.55:
            tags += f" [REPLAY={hm:.2f}]"
        if rms >= 1.0:
            tags += f" [PEAK={rms:.2f}]"
        lines.append(f"S{idx:04d} [{s['start']:.1f}s]{tags} {s['text']}")
    compact = "\n".join(lines)
    chap_str = ", ".join(f"{c.get('title','')} ({c.get('start',0)}s)" for c in chapters[:20]) if chapters else "none"

    prompt = (
        f"You are an elite viral Shorts/Reels/TikTok editor (like OpusClip + BoltMotivation).\n"
        f"Analyze the transcript below ({duration:.0f}s) and extract AS MANY genuinely viral, standalone clips as exist (up to {requested_clips} max).\n"
        f"STRICT QUALITY-ONLY RULES:\n"
        f"1. ONLY include clips that genuinely score >= 82/100 overall. Do NOT pad with filler or weak clips — better to return 5 bangers than 12 mediocre clips.\n"
        f"2. Each clip MUST be 25-58 seconds long and make 100% sense to a cold viewer with zero prior context.\n"
        f"3. Frame 0 (start_sid) MUST be an immediate scroll-stopper hook (bold claim, funny question, tense clash, or vivid story setup) — NEVER start with 'Yeah', 'So basically', or mid-thought.\n"
        f"4. Ending (end_sid) MUST land on a punchline, mic-drop payoff, or clean takeaway — NEVER trail off.\n"
        f"5. Strongly prioritize moments near [REPLAY=...] (YouTube Most Replayed) or [PEAK=...] (vocal energy/laugh spikes), with ZERO overlapping or duplicate topics.\n"
        f"6. Return exact sentence IDs (start_sid, end_sid) from the transcript (e.g. 'S0142', 'S0151').\n\n"
        f"Return STRICT JSON:\n"
        f"{{\"clips\": [{{\"title\": str, \"hook\": str (<=55 chars), \"caption\": str, \"tags\": [str], "
        f"\"broll_keyword\": str|null, \"start_sid\": \"S0001\", \"end_sid\": \"S0010\", "
        f"\"virality\": {{\"overall\": int, \"hook\": int, \"flow\": int, \"payoff\": int, \"completeness\": int, \"rationale\": str}}}}]}}\n\n"
        f"Chapters: {chap_str}\n\n"
        f"Transcript:\n{compact}"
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
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
                },
                timeout=90.0,
            )
            r.raise_for_status()
            raw_json = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        elif llm_cfg["provider"] == "groq":
            key = os.environ["GROQ_API_KEY"]
            candidates = list(dict.fromkeys([
                llm_cfg["model"],
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "llama-3.1-8b-instant",
            ]))
            last_resp = None
            for groq_model in candidates:
                r = httpx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": groq_model,
                        "response_format": {"type": "json_object"},
                        "temperature": 0.3,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=60.0,
                )
                last_resp = r
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                raw_json = r.json()["choices"][0]["message"]["content"]
                break
            else:
                assert last_resp is not None
                last_resp.raise_for_status()
        elif llm_cfg["provider"] == "openai":
            key = os.environ["OPENAI_API_KEY"]
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": llm_cfg["model"],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.3,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=60.0,
            )
            r.raise_for_status()
            raw_json = r.json()["choices"][0]["message"]["content"]

        if not raw_json:
            return None
        parsed = json.loads(raw_json)
        plans = _resolve_llm_clips(
            parsed.get("clips", []), sents, duration, requested_clips, default_opts
        )
        return plans or None
    except Exception as exc:
        import sys
        detail = ""
        resp = getattr(exc, "response", None)
        if resp is not None:
            try:
                detail = f" | body={resp.text[:260]}"
            except Exception:
                pass
        msg = f"[director] LLM ({llm_cfg['provider']}) failed: {exc}{detail}"
        print(msg, file=sys.stderr, flush=True)
        if err_out is not None:
            err_out.append(msg)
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

    llm_errs: list[str] = []
    override = state.get("override_plan")
    if override:
        plans = [ClipPlan(**p) for p in override]
        mode_lbl = "curated LLM plan"
    else:
        llm_cfg = get_llm_config()
        plans = (
            _llm_director(
                words,
                duration,
                requested,
                default_opts,
                llm_cfg,
                heatmap=heatmap,
                chapters=chapters,
                audio_peaks=audio_peaks,
                err_out=llm_errs,
            )
            if llm_cfg
            else None
        )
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
        "logs": llm_errs + [
            f"[director] {mode_lbl} planned {len(serialized)} clips "
            f"(top score={max(p.virality.overall for p in plans)}, packet=director_packet.json)"
        ],
    }
