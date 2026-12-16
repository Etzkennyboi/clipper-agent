"""CLI runner for Pro Studio: `python -m pro_studio "<url_or_file>"`."""
from __future__ import annotations

import argparse
import json
import sys

from pro_studio.config import detect_hardware
from pro_studio.graph import run_job
from pro_studio.state import RenderOptions


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pro_studio", description="Pro Studio AI Clipper (Graph + Swarm + QA Loop)")
    p.add_argument("source", help="YouTube URL or local video path")
    p.add_argument("--clips", type=int, default=8, help="Max number of quality clips to generate (1-20)")
    p.add_argument("--mode", choices=["auto", "podcast", "gaming", "solo"], default="auto")
    p.add_argument("--style", choices=["bolt", "hormozi", "minimal", "cinema"], default="bolt")
    p.add_argument("--layout", choices=["auto", "fill", "split_podcast", "split_gaming", "blur_wide"], default="auto")
    p.add_argument("--camera", choices=["tripod", "gimbal", "opus_punch"], default="tripod")
    p.add_argument("--look", default="slay-05-portrait", help="LUT name (e.g. slay-05-portrait, TEAL-O-SRGB) or 'none'")
    p.add_argument("--lut-strength", type=float, default=0.55)
    p.add_argument("--no-silence-cut", action="store_true")
    p.add_argument("--no-beat-zoom", action="store_true")
    p.add_argument("--no-audio-polish", action="store_true")
    p.add_argument("--broll", action="store_true")
    p.add_argument("--bgm", help="Optional background music audio path (auto-ducked under speech)")
    p.add_argument("--srt", help="Optional local SRT subtitle path")
    p.add_argument("--plan", help="Optional curated ClipPlan JSON file (skips LLM/heuristic director)")
    p.add_argument("--analyze-only", action="store_true", help="Digest audio + export director_packet.json & draft plan without rendering")
    p.add_argument("--job-id", help="Optional explicit job ID (for resume)")
    p.add_argument("--json", action="store_true", help="Output final JSON summary only")
    args = p.parse_args(argv)

    hw = detect_hardware()
    print(f"[pro_studio] hw: encoder={hw.encoder} cuda={hw.cuda_available} workers={hw.max_workers}", file=sys.stderr)

    opts = RenderOptions(
        caption_style=args.style,
        layout=args.layout,
        camera_mode=args.camera,
        lut_name=None if args.look.lower() == "none" else args.look,
        lut_strength=args.lut_strength,
        silence_cut=not args.no_silence_cut,
        beat_zoom=not args.no_beat_zoom,
        audio_polish=not args.no_audio_polish,
        broll=args.broll,
        bgm_path=args.bgm,
    )

    def _log(node: str, payload: dict) -> None:
        for ln in payload.get("logs", []):
            print(ln, file=sys.stderr, flush=True)

    from pathlib import Path

    override_plan = json.loads(Path(args.plan).read_text(encoding="utf-8")) if args.plan else None

    summary = run_job(
        args.source,
        job_id=args.job_id,
        clips=max(1, min(20, args.clips)),
        content_mode=args.mode,
        options=opts,
        srt_path=args.srt,
        override_plan=override_plan,
        analyze_only=args.analyze_only,
        on_event=_log,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
