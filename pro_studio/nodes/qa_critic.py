"""QA Critic node: ffprobe A/V sync, volumedetect, ASS overlaps/profanity, 12-frame sheet, optional Vision LLM."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pysubs2

from pro_studio.config import get_llm_config
from pro_studio.state import ClipResult, QAVerdict


def generate_contact_sheet(video_mp4: Path, sheet_jpg: Path, duration: float) -> Path:
    step = max(0.5, duration / 12.0) if duration > 0 else 1.0
    sheet_jpg.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_mp4),
            "-vf",
            f"fps=1/{step:.3f},scale=270:480,tile=4x3",
            "-frames:v",
            "1",
            str(sheet_jpg),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return sheet_jpg


def _vision_qa(sheet_jpg: Path, llm_cfg: dict[str, str]) -> tuple[bool, list[str]]:
    if not sheet_jpg.is_file():
        return True, []
    try:
        import httpx

        b64 = base64.b64encode(sheet_jpg.read_bytes()).decode("ascii")
        prompt = (
            "Inspect this 4x3 vertical Shorts contact sheet. Return STRICT JSON: "
            "{\"ok\": bool, \"issues\": [str]}. Fail ONLY if a speaker's face is cut in half, "
            "hook text covers a face, or captions are unreadable/cut off."
        )
        if llm_cfg["provider"] == "gemini":
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{llm_cfg['model']}:generateContent",
                params={"key": os.environ["GEMINI_API_KEY"]},
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                            ]
                        }
                    ],
                    "generationConfig": {"responseMimeType": "application/json"},
                },
                timeout=30.0,
            )
            r.raise_for_status()
            parsed = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
            return bool(parsed.get("ok", True)), list(parsed.get("issues", []))
    except Exception:
        pass
    return True, []


def evaluate_clip(res: ClipResult, out_dir: Path) -> QAVerdict:
    mp4 = Path(res.video_path)
    issues: list[str] = []
    patch: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    if not mp4.is_file() or mp4.stat().st_size < 10_000:
        return QAVerdict(clip_id=res.clip_id, passed=False, issues=["missing_or_empty_mp4"])

    if res.hook.strip().endswith("...") and len(res.hook) >= 45:
        issues.append("truncated_hook")
        patch["hook"] = res.hook.rsplit(" ", 1)[0].rstrip(".,;:")

    # 1. ffprobe resolution & A/V sync
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,duration",
            "-of",
            "json",
            str(mp4),
        ],
        text=True,
    )
    streams = json.loads(raw).get("streams", [])
    v_st = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_st = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_st or int(v_st.get("width", 0)) != 1080 or int(v_st.get("height", 0)) != 1920:
        issues.append("not_1080x1920")
    if not a_st:
        issues.append("missing_audio")
    if v_st and a_st:
        vd = float(v_st.get("duration") or 0.0)
        ad = float(a_st.get("duration") or 0.0)
        drift = abs(vd - ad)
        metrics["av_drift_sec"] = round(drift, 4)
        if drift > 0.15:
            issues.append(f"av_drift_{drift:.2f}s")
            patch["silence_cut"] = False

    # 2. volumedetect loudness check
    vol_proc = subprocess.run(
        ["ffmpeg", "-i", str(mp4), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    mean_m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vol_proc.stderr)
    max_m = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vol_proc.stderr)
    if mean_m:
        mean_db = float(mean_m.group(1))
        metrics["mean_volume_db"] = mean_db
        if mean_db < -24.0:
            issues.append(f"audio_too_quiet_{mean_db}dB")
            patch["audio_polish"] = True
    if max_m:
        metrics["max_volume_db"] = float(max_m.group(1))

    # 3. ASS overlap & profanity check
    ass_p = Path(res.ass_path)
    if ass_p.is_file():
        subs = pysubs2.load(str(ass_p))
        caps = [e for e in subs.events if e.style == "Caption"]
        overlaps = sum(1 for i in range(1, len(caps)) if caps[i].start < caps[i - 1].end)
        plain = " ".join(re.sub(r"\{[^}]*\}", "", e.text) for e in caps)
        raw_prof = bool(re.search(r"\b(shit|shitloads|masturbation|fuck|fucking|bitch)\b", plain, re.I))
        metrics["caption_events"] = len(caps)
        metrics["ass_overlaps"] = overlaps
        if overlaps > 0:
            issues.append(f"ass_overlaps_{overlaps}")
        if raw_prof:
            issues.append("unmasked_profanity")

    # 4. 12-frame contact sheet + optional Vision QA
    sheet_p = out_dir / f"{res.clip_id}_sheet.jpg"
    generate_contact_sheet(mp4, sheet_p, res.duration_sec)
    res.sheet_path = str(sheet_p)

    llm_cfg = get_llm_config()
    if llm_cfg and not issues:
        vis_ok, vis_issues = _vision_qa(sheet_p, llm_cfg)
        if not vis_ok and vis_issues:
            issues.extend([f"vision:{x}" for x in vis_issues[:2]])
            patch["layout"] = "blur_wide"

    return QAVerdict(
        clip_id=res.clip_id,
        passed=len(issues) == 0,
        issues=issues,
        patch=patch,
        metrics=metrics,
    )
