"""Audio cleanup and loudness normalization filter builder."""
from __future__ import annotations


def build_audio_filter(audio_polish: bool = True) -> str:
    """Return ffmpeg audio filter chain targeting -14 LUFS / -1.0 dBTP for Shorts."""
    if audio_polish:
        return (
            "highpass=f=80,"
            "afftdn=nf=-25,"
            "acompressor=threshold=-18dB:ratio=2.5:attack=15:release=150,"
            "loudnorm=I=-14:TP=-1.0:LRA=11"
        )
    return "loudnorm=I=-14:TP=-1.0:LRA=11"


def build_bgm_ducking_filter(
    voice_idx: int,
    bgm_idx: int,
    audio_polish: bool = True,
    bgm_volume: float = 0.14,
) -> str:
    """Mix voice with sidechain-ducked background music (ducks under speech, swells on pauses)."""
    v_flt = build_audio_filter(audio_polish)
    vol = max(0.02, min(0.5, float(bgm_volume)))
    return (
        f"[{voice_idx}:a]{v_flt},asplit=2[vmain][vsc];"
        f"[{bgm_idx}:a]volume={vol:.3f},aresample=48000[bgm_raw];"
        f"[bgm_raw][vsc]sidechaincompress=threshold=0.03:ratio=8:attack=15:release=350[bgm_duck];"
        f"[vmain][bgm_duck]amix=inputs=2:duration=first:dropout_transition=0.25,alimiter=limit=0.95[aout]"
    )
