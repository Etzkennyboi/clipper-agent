"""Runtime configuration, hardware auto-detection (NVENC / QSV / CPU), and paths."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)


def get_data_dir() -> Path:
    raw = os.getenv("PRO_STUDIO_DATA_DIR")
    d = Path(raw).expanduser().resolve() if raw else (ROOT_DIR / "pro_studio_data")
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_lut_dirs() -> list[Path]:
    dirs: list[Path] = []
    for cand in (
        ROOT_DIR / "pro_studio" / "assets" / "luts",
        get_data_dir() / "luts",
        ROOT_DIR / "fixes" / "luts",
    ):
        if cand.is_dir():
            dirs.append(cand)
    return dirs


def get_yunet_path() -> Path:
    for cand in (
        ROOT_DIR / "pro_studio" / "assets" / "models" / "face_detection_yunet_2023mar.onnx",
        ROOT_DIR / "fixes" / "models" / "face_detection_yunet_2023mar.onnx",
        get_data_dir() / "models" / "face_detection_yunet_2023mar.onnx",
    ):
        if cand.is_file():
            return cand
    models_dir = ROOT_DIR / "pro_studio" / "assets" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="opencv/face_detection_yunet",
        filename="face_detection_yunet_2023mar.onnx",
        local_dir=str(models_dir),
    )
    return Path(downloaded)


def get_whisper_cache() -> Path:
    autoclip_cache = ROOT_DIR / "autoclip" / "data" / "whisper-models"
    if autoclip_cache.is_dir():
        return autoclip_cache
    d = get_data_dir() / "whisper-models"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass(frozen=True)
class HardwareProfile:
    encoder: str
    encoder_args: tuple[str, ...]
    cuda_available: bool
    whisper_device: str
    whisper_compute: str
    whisper_model: str
    max_workers: int


def _probe_ffmpeg_encoder(ffmpeg_bin: str, encoder: str) -> bool:
    """Smoke-test hardware encoder on a tiny 0.2s stream."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-t",
        "0.2",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=8, check=False)
        return res.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def detect_hardware() -> HardwareProfile:
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"

    cuda_count = 0
    try:
        import ctranslate2

        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0
    cuda_ok = cuda_count > 0

    override_enc = os.getenv("PRO_STUDIO_ENCODER", "").strip()
    if override_enc:
        encoder = override_enc
    elif cuda_ok and _probe_ffmpeg_encoder(ffmpeg_bin, "h264_nvenc"):
        encoder = "h264_nvenc"
    elif _probe_ffmpeg_encoder(ffmpeg_bin, "h264_qsv"):
        encoder = "h264_qsv"
    else:
        encoder = "libx264"

    if encoder == "h264_nvenc":
        enc_args = ("-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-pix_fmt", "yuv420p")
    elif encoder == "h264_qsv":
        enc_args = ("-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "21", "-pix_fmt", "nv12")
    else:
        enc_args = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p")

    if cuda_ok:
        w_device = "cuda"
        w_compute = "float16"
        w_model = os.getenv("PRO_STUDIO_WHISPER_MODEL", "large-v3-turbo")
        auto_workers = min(4, max(2, (os.cpu_count() or 2) // 2))
        workers = int(os.getenv("PRO_STUDIO_MAX_WORKERS", str(auto_workers)))
    else:
        w_device = "cpu"
        w_compute = "int8"
        w_model = os.getenv("PRO_STUDIO_WHISPER_MODEL", "base")
        workers = int(os.getenv("PRO_STUDIO_MAX_WORKERS", "2"))

    return HardwareProfile(
        encoder=encoder,
        encoder_args=enc_args,
        cuda_available=cuda_ok,
        whisper_device=w_device,
        whisper_compute=w_compute,
        whisper_model=w_model,
        max_workers=max(1, workers),
    )


def get_llm_config() -> Optional[dict[str, str]]:
    """Return first configured LLM provider from env without exposing secrets."""
    if os.getenv("GEMINI_API_KEY"):
        return {"provider": "gemini", "model": os.getenv("PRO_STUDIO_GEMINI_MODEL", "gemini-2.5-flash")}
    if os.getenv("GROQ_API_KEY"):
        return {"provider": "groq", "model": os.getenv("PRO_STUDIO_GROQ_MODEL", "llama-3.3-70b-versatile")}
    if os.getenv("OPENAI_API_KEY"):
        return {"provider": "openai", "model": os.getenv("PRO_STUDIO_OPENAI_MODEL", "gpt-4o-mini")}
    if os.getenv("ANTHROPIC_API_KEY"):
        return {"provider": "anthropic", "model": os.getenv("PRO_STUDIO_ANTHROPIC_MODEL", "claude-sonnet-4-20250514")}
    return None
