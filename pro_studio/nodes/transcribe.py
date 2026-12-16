"""Transcribe node: reuses clean SRT fast-path or runs faster-whisper word_timestamps=True."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from pro_studio.config import detect_hardware, get_data_dir, get_whisper_cache
from pro_studio.state import JobState, WordToken

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_to_words(srt_path: Path) -> list[WordToken]:
    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    words: list[WordToken] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        t_idx = -1
        for i, ln in enumerate(lines[:2]):
            mm = _SRT_TIME_RE.search(ln)
            if mm:
                m = mm
                t_idx = i
                break
        if not m:
            continue
        s0 = _hms_to_sec(*m.groups()[:4])
        s1 = max(s0 + 0.1, _hms_to_sec(*m.groups()[4:]))
        text = re.sub(r"<[^>]+>", "", " ".join(lines[t_idx + 1 :])).strip()
        toks = [t for t in text.split() if t]
        if not toks:
            continue
        step = (s1 - s0) / len(toks)
        for j, tok in enumerate(toks):
            words.append(WordToken(start=round(s0 + j * step, 3), end=round(s0 + (j + 1) * step, 3), text=tok))
    return words


def _decode_audio_16k_f32(media_path: str) -> np.ndarray:
    """Decode any audio/video container to 16kHz mono float32 via ffmpeg (bypasses PyAV version mismatches)."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            media_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ],
        stderr=subprocess.DEVNULL,
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


def _transcript_cache_path(source: str, video_path: str) -> Path:
    cache_dir = get_data_dir() / "transcript_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    vp = Path(video_path)
    if vp.is_file():
        st = vp.stat()
        key_raw = f"file::{vp.name}::{st.st_size}::{int(st.st_mtime)}"
    else:
        key_raw = f"url::{source.strip()}"
    h = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{h}.json"


def run_transcribe(state: JobState) -> dict[str, Any]:
    job_dir = Path(state["job_dir"])
    words_cache = job_dir / "words.json"
    if words_cache.is_file():
        cached = json.loads(words_cache.read_text(encoding="utf-8"))
        return {
            "words": cached,
            "stage": "director",
            "logs": [f"[transcribe] loaded {len(cached)} job-cached words"],
        }

    global_cache = _transcript_cache_path(state.get("source", ""), state.get("video_path", ""))
    if global_cache.is_file():
        cached = json.loads(global_cache.read_text(encoding="utf-8"))
        shutil.copy2(global_cache, words_cache)
        return {
            "words": cached,
            "stage": "director",
            "logs": [f"[transcribe] global transcript_cache hit ({len(cached)} words)"],
        }

    srt_raw = state.get("srt_path")
    if srt_raw and Path(srt_raw).is_file():
        words = parse_srt_to_words(Path(srt_raw))
        if words:
            serialized = [w.model_dump() for w in words]
            txt = json.dumps(serialized, ensure_ascii=False)
            words_cache.write_text(txt, encoding="utf-8")
            global_cache.write_text(txt, encoding="utf-8")
            return {
                "words": serialized,
                "stage": "director",
                "logs": [f"[transcribe] fast-path SRT parsed {len(serialized)} words"],
            }

    from faster_whisper import BatchedInferencePipeline, WhisperModel

    hw = detect_hardware()
    cache_dir = get_whisper_cache()
    os.environ["HF_HOME"] = str(cache_dir)

    kwargs: dict[str, Any] = {
        "device": hw.whisper_device,
        "compute_type": hw.whisper_compute,
        "download_root": str(cache_dir),
    }
    if hw.whisper_device == "cpu":
        kwargs["cpu_threads"] = os.cpu_count() or 8

    model = WhisperModel(hw.whisper_model, **kwargs)
    audio_arr = _decode_audio_16k_f32(state["video_path"])
    engine_lbl = f"{hw.whisper_model} ({hw.whisper_device})"
    if hw.whisper_device == "cuda":
        try:
            batched = BatchedInferencePipeline(model=model)
            segments, _ = batched.transcribe(
                audio_arr,
                batch_size=16,
                word_timestamps=True,
                vad_filter=True,
            )
            engine_lbl = f"{hw.whisper_model} (cuda batched)"
        except Exception:
            segments, _ = model.transcribe(
                audio_arr,
                word_timestamps=True,
                vad_filter=True,
                beam_size=5,
            )
    else:
        segments, _ = model.transcribe(
            audio_arr,
            word_timestamps=True,
            vad_filter=True,
            beam_size=1,
        )

    words_out: list[dict[str, Any]] = []
    for seg in segments:
        for w in getattr(seg, "words", []) or []:
            txt = (w.word or "").strip()
            if txt:
                words_out.append({"start": round(float(w.start), 3), "end": round(float(w.end), 3), "text": txt})

    txt = json.dumps(words_out, ensure_ascii=False)
    words_cache.write_text(txt, encoding="utf-8")
    global_cache.write_text(txt, encoding="utf-8")
    return {
        "words": words_out,
        "stage": "director",
        "logs": [f"[transcribe] {engine_lbl} extracted {len(words_out)} words"],
    }
