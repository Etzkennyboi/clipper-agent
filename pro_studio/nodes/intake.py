"""Intake & Classifier node: resolves YouTube URL (yt-dlp + auto-SRT) or local file and detects content mode."""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from pro_studio.config import get_data_dir, get_yunet_path
from pro_studio.state import JobState

_YT_DL_LOCK = threading.Lock()


def is_youtube_url(source: str) -> bool:
    parsed = urlparse(source.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ("youtube.com", "youtu.be"))


def _probe_video(path: Path) -> dict[str, Any]:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(raw)
    fmt = data.get("format", {})
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {
        "duration": float(fmt.get("duration") or 0.0),
        "size": int(fmt.get("size") or 0),
        "width": int(vstream.get("width") or 0),
        "height": int(vstream.get("height") or 0),
        "vcodec": vstream.get("codec_name", ""),
        "acodec": astream.get("codec_name", ""),
    }


def compute_audio_energy_peaks(media_path: Path, top_k: int = 12, min_gap_sec: int = 15) -> list[dict[str, Any]]:
    """Compute 1-second normalized RMS audio energy peaks for viral moment mining."""
    try:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(media_path),
                "-ac",
                "1",
                "-ar",
                "8000",
                "-f",
                "s16le",
                "-",
            ],
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    if len(raw) < 16000:
        return []
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n_secs = len(samples) // 8000
    if n_secs < 2:
        return []
    frames = samples[: n_secs * 8000].reshape(n_secs, 8000)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p95 = float(np.percentile(rms, 95)) or 1.0
    norm = np.clip(rms / p95, 0.0, 1.5)
    order = np.argsort(norm)[::-1]
    peaks: list[dict[str, Any]] = []
    for idx in order:
        sec = int(idx)
        if any(abs(sec - p["time"]) < min_gap_sec for p in peaks):
            continue
        peaks.append({"time": float(sec), "energy": round(float(norm[idx]), 3)})
        if len(peaks) >= top_k:
            break
    peaks.sort(key=lambda x: x["time"])
    return peaks


def _yt_dlp_base_opts(clients: list[str] | None = None) -> dict[str, Any]:
    """Build yt-dlp options resilient to Colab/datacenter 403s, with optional cookies.txt."""
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
    }
    if clients:
        opts["extractor_args"] = {"youtube": {"player_client": clients}}
    env_cookie = os.getenv("PRO_STUDIO_YOUTUBE_COOKIES", "").strip()
    candidates = [Path(env_cookie)] if env_cookie else []
    candidates.extend([get_data_dir() / "cookies.txt", Path("/content/cookies.txt")])
    for cp in candidates:
        if cp.is_file() and cp.stat().st_size > 10:
            opts["cookiefile"] = str(cp)
            break
    return opts


def digest_youtube_url(url: str) -> tuple[Path, dict[str, Any]]:
    """Metadata-first YouTube digest: caches heatmap/chapters + audio-only (no full video download)."""
    import yt_dlp

    with yt_dlp.YoutubeDL({**_yt_dlp_base_opts(["web", "android_vr", "tv_embedded"]), "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)

    vid_id = str(info.get("id") or "yt_video")
    cache_dir = get_data_dir() / "media_cache" / vid_id
    cache_dir.mkdir(parents=True, exist_ok=True)

    heatmap_raw = info.get("heatmap") or []
    heatmap = [
        {
            "start": round(float(h.get("start_time", 0.0)), 2),
            "end": round(float(h.get("end_time", 0.0)), 2),
            "value": round(float(h.get("value", 0.0)), 4),
        }
        for h in heatmap_raw
        if isinstance(h, dict)
    ]
    chapters_raw = info.get("chapters") or []
    chapters = [
        {
            "start": round(float(c.get("start_time", 0.0)), 2),
            "end": round(float(c.get("end_time", 0.0)), 2),
            "title": str(c.get("title") or "").strip(),
        }
        for c in chapters_raw
        if isinstance(c, dict)
    ]
    meta = {
        "video_id": vid_id,
        "title": str(info.get("title") or "").strip(),
        "duration": float(info.get("duration") or 0.0),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
        "heatmap": heatmap,
        "chapters": chapters,
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    existing_audio = [p for p in cache_dir.glob("audio.*") if p.is_file() and p.stat().st_size > 1024]
    if existing_audio:
        return existing_audio[0], meta

    audio_path: Path | None = None
    last_err: Exception | None = None
    for client_try, fmt_str in (
        (None, "bestaudio/best"),
        (["web", "tv_embedded"], "bestaudio/best"),
        (["android_vr", "android"], "bestaudio/best"),
        (None, "best"),
    ):
        opts: dict[str, Any] = {
            **_yt_dlp_base_opts(client_try),
            "outtmpl": str(cache_dir / "audio.%(ext)s"),
            "format": fmt_str,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                dl_info = ydl.extract_info(url, download=True)
                audio_path = Path(ydl.prepare_filename(dl_info))
            if audio_path.is_file() and audio_path.stat().st_size > 1024:
                break
        except Exception as exc:
            last_err = exc
            for partial in cache_dir.glob("audio.*.part"):
                partial.unlink(missing_ok=True)
            audio_path = None

    if audio_path is None or not audio_path.is_file():
        found = [p for p in cache_dir.glob("audio.*") if p.is_file() and not p.name.endswith(".part")]
        if not found:
            raise RuntimeError(
                f"YouTube audio download failed ({last_err}). "
                "On Colab IPs, YouTube may require cookies.txt (place at /content/cookies.txt) or uploading the MP4 directly."
            )
        audio_path = found[0]
    return audio_path, meta


def _download_full_youtube_cached(url: str) -> Path:
    """Fallback when ffmpeg --download-sections hits 403: download 1080p/720p once via yt-dlp native HTTP."""
    import yt_dlp

    with yt_dlp.YoutubeDL({**_yt_dlp_base_opts(None), "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    vid_id = str(info.get("id") or "yt_video")
    cache_dir = get_data_dir() / "media_cache" / vid_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_mp4 = cache_dir / "video_1080p.mp4"
    if cached_mp4.is_file() and cached_mp4.stat().st_size > 1024 * 100:
        return cached_mp4

    last_err: Exception | None = None
    for client_try, fmt_str in (
        (None, "bv*[height<=1080]+ba/b[height<=1080]/best"),
        (["web", "tv_embedded"], "bv*[height<=1080]+ba/b[height<=1080]/best"),
        (None, "best"),
    ):
        opts: dict[str, Any] = {
            **_yt_dlp_base_opts(client_try),
            "outtmpl": str(cache_dir / "video_1080p.%(ext)s"),
            "format": fmt_str,
            "merge_output_format": "mp4",
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            if cached_mp4.is_file() and cached_mp4.stat().st_size > 1024 * 100:
                return cached_mp4
            found = [p for p in cache_dir.glob("video_1080p.*") if p.is_file() and not p.name.endswith(".part")]
            if found:
                found[0].replace(cached_mp4)
                return cached_mp4
        except Exception as exc:
            last_err = exc
    raise FileNotFoundError(f"Full cached YouTube download failed for {url}: {last_err}")


def download_youtube_section(
    url: str,
    start: float,
    end: float,
    dst_mp4: Path,
    pad_sec: float = 2.0,
) -> tuple[Path, float]:
    """Surgical 1080p clip download (HLS section first, automatic native-cached fallback on ffmpeg 403)."""
    import yt_dlp
    from yt_dlp.utils import download_range_func

    sec_start = max(0.0, round(start - pad_sec, 2))
    sec_end = round(end + pad_sec, 2)
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    stem = dst_mp4.with_suffix("")

    last_err: Exception | None = None
    attempts = [
        (None, "bv*[height<=1080][protocol^=m3u8]+ba[protocol^=m3u8]/b[height<=1080][protocol^=m3u8]"),
        (None, "bv*[height<=1080]+ba/b[height<=1080]/b"),
    ]
    with _YT_DL_LOCK:
        # Reuse already-cached full video immediately if a previous clip fell back to it
        try:
            with yt_dlp.YoutubeDL({**_yt_dlp_base_opts(None), "skip_download": True}) as ydl:
                vid_id = str(ydl.extract_info(url, download=False).get("id") or "")
            if vid_id:
                cached_mp4 = get_data_dir() / "media_cache" / vid_id / "video_1080p.mp4"
                if cached_mp4.is_file() and cached_mp4.stat().st_size > 1024 * 100:
                    subprocess.run(
                        [
                            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-ss", f"{sec_start:.3f}", "-i", str(cached_mp4),
                            "-t", f"{max(0.5, sec_end - sec_start):.3f}",
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
                            "-c:a", "aac", "-b:a", "192k", str(dst_mp4),
                        ],
                        check=True,
                    )
                    return dst_mp4, sec_start
        except Exception:
            pass

        for client_try, fmt_str in attempts:
            opts: dict[str, Any] = {
                **_yt_dlp_base_opts(client_try),
                "outtmpl": str(stem) + ".%(ext)s",
                "format": fmt_str,
                "merge_output_format": "mp4",
                "download_ranges": download_range_func(None, [(sec_start, sec_end)]),
                "force_keyframes_at_cuts": True,
            }
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([url])
                if dst_mp4.is_file() and dst_mp4.stat().st_size > 1024:
                    return dst_mp4, sec_start
            except Exception as exc:
                last_err = exc
                for partial in dst_mp4.parent.glob(f"{stem.name}.*.part"):
                    partial.unlink(missing_ok=True)

        # Fallback: native yt-dlp full download once into media_cache, then fast local ffmpeg slice
        cached_mp4 = _download_full_youtube_cached(url)
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{sec_start:.3f}", "-i", str(cached_mp4),
                "-t", f"{max(0.5, sec_end - sec_start):.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
                "-c:a", "aac", "-b:a", "192k", str(dst_mp4),
            ],
            check=True,
        )
    if not dst_mp4.is_file():
        raise FileNotFoundError(f"Section download failed for {url} [{sec_start}-{sec_end}]: {last_err}")
    return dst_mp4, sec_start


def _extract_keyframes_and_classify(video_path: Path, kf_dir: Path, duration: float, requested_mode: str) -> tuple[list[str], str]:
    kf_dir.mkdir(parents=True, exist_ok=True)
    count = 6
    step = max(1.0, duration / (count + 1)) if duration > 0 else 2.0
    saved: list[str] = []
    for idx in range(1, count + 1):
        at = min(max(0.5, step * idx), max(0.5, duration - 0.5))
        dst = kf_dir / f"kf_{idx:02d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{at:.2f}", "-i", str(video_path), "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "4", str(dst)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if dst.is_file():
            saved.append(str(dst))

    if requested_mode in ("podcast", "gaming", "solo"):
        return saved, requested_mode

    yunet = get_yunet_path()
    corner_hits = 0
    multi_hits = 0
    solo_hits = 0
    for kfp in saved:
        img = cv2.imread(kfp)
        if img is None:
            continue
        h, w = img.shape[:2]
        det = cv2.FaceDetectorYN.create(str(yunet), "", (w, h), 0.65, 0.3, 10)
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            continue
        if len(faces) >= 2:
            multi_hits += 1
            continue
        f = faces[0]
        cx = float(f[0] + f[2] / 2.0) / w
        cy = float(f[1] + f[3] / 2.0) / h
        fw = float(f[2]) / w
        # Small corner facecam heuristic for gaming streams
        if fw < 0.14 and (cx < 0.25 or cx > 0.75) and (cy < 0.32 or cy > 0.65):
            corner_hits += 1
        else:
            solo_hits += 1

    if corner_hits >= max(2, len(saved) // 2):
        mode = "gaming"
    elif multi_hits >= 1:
        mode = "podcast"
    elif solo_hits >= 1:
        mode = "solo"
    else:
        mode = "podcast"
    return saved, mode


def run_intake(state: JobState) -> dict[str, Any]:
    job_dir = Path(state["job_dir"])
    raw_dir = job_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source = state["source"].strip()
    srt_path: str | None = state.get("srt_path")
    requested_mode = state.get("content_mode", "auto")

    if is_youtube_url(source):
        audio_path, yt_meta = digest_youtube_url(source)
        probe = _probe_video(audio_path)
        duration = yt_meta["duration"] or probe["duration"]
        meta = {**probe, **yt_meta, "duration": duration}
        audio_peaks = compute_audio_energy_peaks(audio_path)
        detected_mode = requested_mode if requested_mode in ("podcast", "gaming", "solo") else "podcast"
        return {
            "video_path": str(audio_path),
            "is_audio_only": True,
            "video_id": yt_meta["video_id"],
            "srt_path": srt_path,
            "video_meta": meta,
            "heatmap": yt_meta["heatmap"],
            "chapters": yt_meta["chapters"],
            "audio_peaks": audio_peaks,
            "keyframes": [],
            "detected_mode": detected_mode,
            "stage": "transcribe",
            "logs": [
                f"[intake] YouTube audio-only digest cached ({yt_meta['video_id']}, {duration:.1f}s, "
                f"{len(yt_meta['heatmap'])} heatmap pts, {len(yt_meta['chapters'])} chapters, {len(audio_peaks)} audio peaks)"
            ],
        }

    vid_path = Path(source).expanduser().resolve()
    if not vid_path.is_file():
        raise FileNotFoundError(f"Source video not found: {vid_path}")

    meta = _probe_video(vid_path)
    audio_peaks = compute_audio_energy_peaks(vid_path)
    keyframes, detected_mode = _extract_keyframes_and_classify(
        vid_path, job_dir / "keyframes", meta["duration"], requested_mode
    )
    return {
        "video_path": str(vid_path),
        "is_audio_only": False,
        "video_id": "",
        "srt_path": srt_path,
        "video_meta": meta,
        "heatmap": [],
        "chapters": [],
        "audio_peaks": audio_peaks,
        "keyframes": keyframes,
        "detected_mode": detected_mode,
        "stage": "transcribe",
        "logs": [
            f"[intake] mode={detected_mode} duration={meta['duration']:.1f}s {meta['width']}x{meta['height']} "
            f"({len(audio_peaks)} audio peaks)"
        ],
    }
