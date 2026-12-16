"""Single-pass hardware-accelerated clip renderer (tracking + LUT + audio polish + ASS + ZIP kit)."""
from __future__ import annotations

import json
import math
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Optional

from pro_studio.config import detect_hardware, get_yunet_path
from pro_studio.media.audio import build_audio_filter, build_bgm_ducking_filter
from pro_studio.media.broll import resolve_broll
from pro_studio.media.captions import build_ass_file
from pro_studio.media.lut_engine import preblend_cube, resolve_lut
from pro_studio.media.timeline import TimelineMap, apply_timeline_cut
from pro_studio.media.tracker import OUT_H, OUT_W, analyze_video_framing
from pro_studio.state import ClipPlan, ClipResult, WordToken


def extract_segment(src_mp4: Path, dst_mp4: Path, start: float, end: float) -> Path:
    dur = max(0.5, end - start)
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(src_mp4),
        "-t",
        f"{dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dst_mp4


def _probe_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out or 0.0)


def _compute_beat_windows(words: list[WordToken], duration: float) -> list[tuple[float, float]]:
    """Return alternating 1.07x emphasis windows aligned to sentence starts."""
    windows: list[tuple[float, float]] = []
    if not words:
        return windows
    sentence_starts: list[float] = [words[0].start]
    for i in range(len(words) - 1):
        if words[i].text.endswith((".", "?", "!")):
            sentence_starts.append(words[i + 1].start)
    for idx, t0 in enumerate(sentence_starts):
        if idx % 2 == 1 and t0 + 1.5 < duration:
            t1 = sentence_starts[idx + 1] if idx + 1 < len(sentence_starts) else min(duration, t0 + 5.0)
            windows.append((t0, min(t1, t0 + 5.0)))
    return windows


def _zoom_at(
    t_sec: float,
    windows: list[tuple[float, float]],
    camera_mode: str = "tripod",
    ramp: float = 0.25,
) -> float:
    """Compute zoom factor for tripod (1.0), opus_punch (clean 1.08 cut), or gimbal (cosine ease)."""
    if camera_mode == "tripod":
        return 1.0
    for a, b in windows:
        if a <= t_sec <= b:
            if camera_mode == "opus_punch":
                return 1.08
            if b - a <= 2.0 * ramp:
                mid = 0.5 * (a + b)
                p = (t_sec - a) / max(0.01, mid - a) if t_sec <= mid else (b - t_sec) / max(0.01, b - mid)
            elif t_sec < a + ramp:
                p = (t_sec - a) / ramp
            elif t_sec > b - ramp:
                p = (b - t_sec) / ramp
            else:
                p = 1.0
            ease = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, p)))
            return 1.0 + 0.07 * ease
    return 1.0


def _build_native_shot_filtergraph(
    shot_plans,
    fps: float,
    src_w: int,
    src_h: int,
    crop_w: int,
    beat_windows: list[tuple[float, float]],
    out_dir: Path,
    clip_id: str,
    seg_cut: Path,
    pre_filters: str = "",
    camera_mode: str = "tripod",
    vignette: str = "",
) -> tuple[list[str], str, list[Path], int]:
    """Build pure-FFmpeg per-frame sendcmd filtergraph (single-stream fast path for all-fill clips)."""
    temp_files: list[Path] = []
    max_x_base = max(0, src_w - crop_w)
    pre_chain = f"{pre_filters}," if pre_filters else ""
    vig_chain = f",vignette={vignette}" if vignette else ""

    # Fast single-stream path when every shot is "fill" (zero concat seams, zero duplicate frames)
    if shot_plans and all(s.layout == "fill" for s in shot_plans):
        if camera_mode == "gimbal" and src_h < OUT_H:
            # Upscale to 1920p height BEFORE cropping -> 4x finer native 1px pan/zoom precision
            scale_f = OUT_H / float(src_h)
            up_w = int(round(src_w * scale_f)) & ~1
            up_h = OUT_H
            up_crop_w = OUT_W
            max_up_x = max(0, up_w - up_crop_w)
            first_cx = (shot_plans[0].cx_frames[0] if shot_plans[0].cx_frames else (src_w / 2.0)) * scale_f
            init_x = max(0, min(max_up_x, int(round(first_cx - up_crop_w / 2.0))))
            cmd_lines: list[str] = []
            prev_state: tuple[int, int, int, int] | None = None
            for shot in shot_plans:
                for rel_fi, cx in enumerate(shot.cx_frames):
                    abs_t = (shot.start + rel_fi) / fps
                    zf = _zoom_at(abs_t, beat_windows, camera_mode=camera_mode) if beat_windows else 1.0
                    ew = int(round(up_crop_w / zf)) & ~1
                    eh = int(round(up_h / zf)) & ~1
                    ex = max(0, min(up_w - ew, int(round(cx * scale_f - ew / 2.0))))
                    ey = max(0, int(round((up_h - eh) * 0.35)))
                    cur_state = (ex, ey, ew, eh)
                    if cur_state != prev_state:
                        cmd_t = max(0.0, ((shot.start + rel_fi) - 0.4) / fps)
                        cmd_lines.append(f"{cmd_t:.4f} crop@c0 x {ex}, crop@c0 y {ey}, crop@c0 w {ew}, crop@c0 h {eh};")
                        prev_state = cur_state

            src_ref = f"[0:v]{pre_chain}setpts=PTS-STARTPTS,scale={up_w}:{up_h}:flags=lanczos"
            if len(cmd_lines) > 1:
                cmd_file = out_dir / f"{clip_id}_cmd_all.txt"
                cmd_file.write_text("\n".join(cmd_lines) + "\n", encoding="utf-8")
                temp_files.append(cmd_file)
                cmd_esc = str(cmd_file.resolve()).replace("\\", "/").replace(":", "\\:")
                fc = f"{src_ref},sendcmd=f='{cmd_esc}',crop@c0=w={up_crop_w}:h={up_h}:x={init_x}:y=0,scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[vframed]"
            else:
                ex, ey, ew, eh = prev_state or (init_x, 0, up_crop_w, up_h)
                fc = f"{src_ref},crop=w={ew}:h={eh}:x={ex}:y={ey},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[vframed]"
            return ["-i", str(seg_cut)], fc, temp_files, 0

        first_cx = shot_plans[0].cx_frames[0] if shot_plans[0].cx_frames else (src_w / 2.0)
        init_x = max(0, min(max_x_base, int(round(first_cx - crop_w / 2.0))))
        cmd_lines = []
        prev_state = None
        for shot in shot_plans:
            for rel_fi, cx in enumerate(shot.cx_frames):
                abs_t = (shot.start + rel_fi) / fps
                zf = _zoom_at(abs_t, beat_windows, camera_mode=camera_mode) if beat_windows else 1.0
                ew = int(round(crop_w / zf)) & ~1
                eh = int(round(src_h / zf)) & ~1
                ex = max(0, min(src_w - ew, int(round(cx - ew / 2.0))))
                ey = max(0, int(round((src_h - eh) * 0.35)))
                cur_state = (ex, ey, ew, eh)
                if cur_state != prev_state:
                    cmd_t = max(0.0, ((shot.start + rel_fi) - 0.4) / fps)
                    cmd_lines.append(f"{cmd_t:.4f} crop@c0 x {ex}, crop@c0 y {ey}, crop@c0 w {ew}, crop@c0 h {eh};")
                    prev_state = cur_state

        src_ref = f"[0:v]{pre_chain}setpts=PTS-STARTPTS"
        if len(cmd_lines) > 1:
            cmd_file = out_dir / f"{clip_id}_cmd_all.txt"
            cmd_file.write_text("\n".join(cmd_lines) + "\n", encoding="utf-8")
            temp_files.append(cmd_file)
            cmd_esc = str(cmd_file.resolve()).replace("\\", "/").replace(":", "\\:")
            fc = f"{src_ref},sendcmd=f='{cmd_esc}',crop@c0=w={crop_w}:h={src_h}:x={init_x}:y=0{vig_chain},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[vframed]"
        else:
            ex, ey, ew, eh = prev_state or (init_x, 0, crop_w, src_h)
            fc = f"{src_ref},crop=w={ew}:h={eh}:x={ex}:y={ey}{vig_chain},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[vframed]"
        return ["-i", str(seg_cut)], fc, temp_files, 0

    input_args: list[str] = []
    branches: list[str] = []

    for k, shot in enumerate(shot_plans):
        input_args.extend(["-i", str(seg_cut)])
        src_ref = f"[{k}:v]trim=start_frame={shot.start}:end_frame={shot.end},setpts=PTS-STARTPTS"
        if pre_filters:
            src_ref = f"{src_ref},{pre_filters}"

        if shot.layout == "split_podcast":
            panel_h = (OUT_H - 4) // 2
            panel_src_w = min(src_w // 2, int(round(crop_w * 1.35)))
            panel_src_h = min(src_h, int(round(panel_src_w * panel_h / OUT_W)))
            y0 = max(0, int(round((src_h - panel_src_h) * 0.25)))
            max_px = max(0, src_w - panel_src_w)
            lx0 = max(0, min(max_px, int(round(shot.left_cx - panel_src_w / 2.0))))
            rx0 = max(0, min(max_px, int(round(shot.right_cx - panel_src_w / 2.0))))
            branches.append(
                f"{src_ref},split=2[s{k}a][s{k}b];"
                f"[s{k}a]crop=w={panel_src_w}:h={panel_src_h}:x={lx0}:y={y0},scale={OUT_W}:{panel_h}:flags=lanczos,setsar=1[t{k}];"
                f"[s{k}b]crop=w={panel_src_w}:h={panel_src_h}:x={rx0}:y={y0},scale={OUT_W}:{panel_h}:flags=lanczos,setsar=1,pad={OUT_W}:{panel_h + 4}:0:4:color=black[b{k}];"
                f"[t{k}][b{k}]vstack=inputs=2,setsar=1[v{k}]"
            )
        elif shot.layout == "split_gaming":
            top_h = 672
            bot_h = OUT_H - top_h - 4
            cx0, cy0, cw, ch = shot.cam_rect
            game_w = min(src_w, int(round(src_h * OUT_W / bot_h)))
            gx0 = max(0, (src_w - game_w) // 2)
            branches.append(
                f"{src_ref},split=2[s{k}a][s{k}b];"
                f"[s{k}a]crop=w={cw}:h={ch}:x={cx0}:y={cy0},scale={OUT_W}:{top_h}:flags=lanczos,setsar=1[t{k}];"
                f"[s{k}b]crop=w={game_w}:h={src_h}:x={gx0}:y=0,scale={OUT_W}:{bot_h}:flags=lanczos,setsar=1,pad={OUT_W}:{bot_h + 4}:0:4:color=black[b{k}];"
                f"[t{k}][b{k}]vstack=inputs=2,setsar=1[v{k}]"
            )
        elif shot.layout == "blur_wide":
            branches.append(
                f"{src_ref},split=2[s{k}a][s{k}b];"
                f"[s{k}a]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},setsar=1,boxblur=20:2,eq=brightness=-0.12[bg{k}];"
                f"[s{k}b]scale={OUT_W}:-2:flags=lanczos,setsar=1[fg{k}];"
                f"[bg{k}][fg{k}]overlay=(W-w)/2:(H-h)/2,setsar=1[v{k}]"
            )
        else:
            # Per-frame (step=1) smooth sendcmd tracking + eased beat zoom
            init_cx = shot.cx_frames[0] if shot.cx_frames else (src_w / 2.0)
            init_x = max(0, min(max_x_base, int(round(init_cx - crop_w / 2.0))))
            cmd_lines = []
            prev_state = None
            for rel_fi, cx in enumerate(shot.cx_frames):
                abs_t = (shot.start + rel_fi) / fps
                rel_t = rel_fi / fps
                zf = _zoom_at(abs_t, beat_windows, camera_mode=camera_mode) if beat_windows else 1.0
                ew = int(round(crop_w / zf)) & ~1
                eh = int(round(src_h / zf)) & ~1
                ex = max(0, min(src_w - ew, int(round(cx - ew / 2.0))))
                ey = max(0, int(round((src_h - eh) * 0.35)))
                cur_state = (ex, ey, ew, eh)
                if cur_state != prev_state:
                    cmd_t = max(0.0, (rel_fi - 0.4) / fps)
                    cmd_lines.append(f"{cmd_t:.4f} crop@c{k} x {ex}, crop@c{k} y {ey}, crop@c{k} w {ew}, crop@c{k} h {eh};")
                    prev_state = cur_state

            if len(cmd_lines) > 1:
                cmd_file = out_dir / f"{clip_id}_cmd_{k}.txt"
                cmd_file.write_text("\n".join(cmd_lines) + "\n", encoding="utf-8")
                temp_files.append(cmd_file)
                cmd_esc = str(cmd_file.resolve()).replace("\\", "/").replace(":", "\\:")
                branches.append(
                    f"{src_ref},sendcmd=f='{cmd_esc}',crop@c{k}=w={crop_w}:h={src_h}:x={init_x}:y=0,scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[v{k}]"
                )
            else:
                ex, ey, ew, eh = prev_state or (init_x, 0, crop_w, src_h)
                branches.append(
                    f"{src_ref},crop=w={ew}:h={eh}:x={ex}:y={ey},scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[v{k}]"
                )

    n = len(shot_plans)
    if n == 1:
        concat_expr = ";".join(branches).removesuffix("[v0]") + "[vframed]"
    else:
        ins = "".join(f"[v{k}]" for k in range(n))
        concat_expr = ";".join(branches) + f";{ins}concat=n={n}:v=1:a=0[vframed]"
    audio_idx = n
    input_args.extend(["-i", str(seg_cut)])
    return input_args, concat_expr, temp_files, audio_idx


def render_clip(
    source_video: Path,
    clip: ClipPlan,
    all_words: list[WordToken],
    out_dir: Path,
    content_mode: str = "podcast",
    retries: int = 0,
) -> ClipResult:
    """Render one clip end-to-end with hardware encoding and atomic output."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware()
    yunet_path = get_yunet_path()
    opts = clip.options

    seg_raw = out_dir / f"{clip.clip_id}_raw_seg.mp4"
    seg_cut = out_dir / f"{clip.clip_id}_cut_seg.mp4"
    ass_path = out_dir / f"{clip.clip_id}.ass"
    final_mp4 = out_dir / f"{clip.clip_id}.mp4"
    tmp_mp4 = out_dir / f"{clip.clip_id}.tmp.mp4"
    cover_jpg = out_dir / f"{clip.clip_id}_cover.jpg"
    kit_zip = out_dir / f"{clip.clip_id}_kit.zip"

    # 1. Extract segment (plus optional hook-first cold-open teaser) and slice clip-local words
    extract_segment(source_video, seg_raw, clip.start, clip.end)
    teaser_dur = 0.0
    teaser_words: list[WordToken] = []
    if (
        clip.teaser_start is not None
        and clip.teaser_end is not None
        and clip.teaser_end > clip.teaser_start + 0.4
    ):
        teaser_seg = out_dir / f"{clip.clip_id}_teaser_seg.mp4"
        merged_raw = out_dir / f"{clip.clip_id}_merged_raw.mp4"
        extract_segment(source_video, teaser_seg, clip.teaser_start, clip.teaser_end)
        teaser_dur = _probe_duration(teaser_seg)
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(teaser_seg), "-i", str(seg_raw),
                "-filter_complex", "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]",
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                str(merged_raw),
            ],
            check=True,
        )
        teaser_seg.unlink(missing_ok=True)
        merged_raw.replace(seg_raw)
        teaser_words = [
            WordToken(
                start=max(0.0, w.start - clip.teaser_start),
                end=min(teaser_dur, w.end - clip.teaser_start),
                text=w.text,
            )
            for w in all_words
            if w.end > clip.teaser_start and w.start < clip.teaser_end
        ]

    raw_dur = _probe_duration(seg_raw)
    clip_words = teaser_words + [
        WordToken(
            start=max(teaser_dur, (w.start - clip.start) + teaser_dur),
            end=min(raw_dur, (w.end - clip.start) + teaser_dur),
            text=w.text,
        )
        for w in all_words
        if w.end > clip.start and w.start < clip.end
    ]

    # 2. Optional silence jump-cutting via unified TimelineMap
    if opts.silence_cut and clip_words:
        tmap = TimelineMap.from_words(clip_words, raw_dur)
        apply_timeline_cut(seg_raw, seg_cut, tmap)
        final_words = tmap.remap_words(clip_words)
    else:
        seg_cut = seg_raw
        final_words = clip_words

    cut_dur = _probe_duration(seg_cut)

    # 3. Build zero-overlap ASS captions
    build_ass_file(final_words, clip.hook, ass_path, preset=opts.caption_style)

    # 4. Analyze shots with half-res YuNet + Norfair + mouth-motion ASD
    fps, src_w, src_h, crop_w, shot_plans, _ = analyze_video_framing(
        seg_cut,
        yunet_path,
        requested_layout=opts.layout,
        content_mode=content_mode,
        camera_mode=opts.camera_mode,
    )
    beat_windows = _compute_beat_windows(final_words, cut_dur) if (opts.beat_zoom and opts.camera_mode != "tripod") else []

    # 5. Native FFmpeg shot-based filtergraph (zero Python per-frame piping)
    lut_path = resolve_lut(opts.lut_name)
    lut_filter: str | None = None
    if lut_path is not None and opts.lut_strength > 0.01:
        blended_lut = preblend_cube(lut_path, opts.lut_strength)
        lut_esc = str(blended_lut.resolve()).replace("\\", "/").replace(":", "\\:")
        lut_filter = f"lut3d=file='{lut_esc}':interp=tetrahedral"

    broll_path = resolve_broll(clip.broll_keyword) if opts.broll else None
    ass_esc = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
    fonts_dir = Path(__file__).resolve().parent.parent / "assets" / "fonts"
    if fonts_dir.is_dir():
        fonts_esc = str(fonts_dir.resolve()).replace("\\", "/").replace(":", "\\:")
        ass_filter = f"ass='{ass_esc}':fontsdir='{fonts_esc}'"
    else:
        ass_filter = f"ass='{ass_esc}'"
    audio_flt = build_audio_filter(opts.audio_polish)

    pre_steps: list[str] = []
    if src_h < 720:
        pre_steps.append("hqdn3d=1.2:1.2:3:3")
    if lut_filter:
        pre_steps.append(lut_filter)

    post_steps: list[str] = []
    if opts.cas > 0:
        post_steps.append(f"cas={opts.cas:.2f}")
    all_fill_fast = bool(shot_plans) and all(s.layout == "fill" for s in shot_plans) and opts.camera_mode != "gimbal"
    if opts.vignette and not all_fill_fast:
        post_steps.append(f"vignette={opts.vignette}")

    shot_inputs, shot_fc, temp_cmd_files, audio_idx = _build_native_shot_filtergraph(
        shot_plans, fps, src_w, src_h, crop_w, beat_windows, out_dir, clip.clip_id,
        seg_cut=seg_cut, pre_filters=",".join(pre_steps), camera_mode=opts.camera_mode,
        vignette=opts.vignette if all_fill_fast else "",
    )

    cmd: list[str] = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *shot_inputs,
    ]
    next_idx = audio_idx + 1
    bgm_p = Path(opts.bgm_path).expanduser() if opts.bgm_path else None
    bgm_idx: int | None = None
    if bgm_p is not None and bgm_p.is_file():
        bgm_idx = next_idx
        next_idx += 1
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_p)])

    if bgm_idx is not None:
        audio_chain = build_bgm_ducking_filter(audio_idx, bgm_idx, opts.audio_polish, opts.bgm_volume)
    else:
        audio_chain = f"[{audio_idx}:a]{audio_flt}[aout]"

    if broll_path is not None:
        broll_idx = next_idx
        cmd.extend(["-i", str(broll_path)])
        post_str = ",".join(post_steps) if post_steps else "null"
        fc = (
            f"{shot_fc};"
            f"[vframed]{post_str}[base];"
            f"[{broll_idx}:v]trim=0:3.0,setpts=PTS-STARTPTS+3.5/TB,scale=1080:720:force_original_aspect_ratio=increase,crop=1080:720,"
            f"fade=t=in:st=3.5:d=0.25:alpha=1,fade=t=out:st=6.25:d=0.25:alpha=1[br];"
            f"[base][br]overlay=0:180:enable='between(t,3.5,6.5)'[withbr];"
            f"[withbr]{ass_filter}[vout];"
            f"{audio_chain}"
        )
    else:
        post_steps.append(ass_filter)
        fc = f"{shot_fc};[vframed]{','.join(post_steps)}[vout];{audio_chain}"

    cmd.extend(
        [
            "-filter_complex",
            fc,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            *hw.encoder_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            str(tmp_mp4),
        ]
    )

    err_log = out_dir / f"{clip.clip_id}_ffmpeg.log"
    with err_log.open("wb") as err_fp:
        res_proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err_fp, check=False)

    for tf in temp_cmd_files:
        tf.unlink(missing_ok=True)

    if res_proc.returncode != 0:
        err_msg = err_log.read_text(encoding="utf-8", errors="replace")[-800:] if err_log.is_file() else ""
        raise RuntimeError(f"ffmpeg render failed ({hw.encoder}): {err_msg}")
    err_log.unlink(missing_ok=True)

    tmp_mp4.replace(final_mp4)
    seg_raw.unlink(missing_ok=True)
    if seg_cut != seg_raw:
        seg_cut.unlink(missing_ok=True)

    # 6. Extract cover image + package ZIP publish kit
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{min(2.0, cut_dur * 0.25):.2f}",
            "-i",
            str(final_mp4),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(cover_jpg),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    meta_json = {
        "clip_id": clip.clip_id,
        "title": clip.title,
        "hook": clip.hook,
        "caption": clip.caption,
        "tags": clip.tags,
        "virality": clip.virality.model_dump(),
        "options": opts.model_dump(),
        "encoder": hw.encoder,
    }
    with zipfile.ZipFile(kit_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf_out:
        zf_out.write(final_mp4, arcname=final_mp4.name)
        if cover_jpg.is_file():
            zf_out.write(cover_jpg, arcname=cover_jpg.name)
        zf_out.writestr("post.json", json.dumps(meta_json, indent=2, ensure_ascii=False))

    out_dur = _probe_duration(final_mp4)
    elapsed = round(time.perf_counter() - t_start, 2)
    return ClipResult(
        clip_id=clip.clip_id,
        title=clip.title,
        hook=clip.hook,
        virality=clip.virality,
        options=opts,
        video_path=str(final_mp4),
        cover_path=str(cover_jpg) if cover_jpg.is_file() else "",
        kit_path=str(kit_zip),
        ass_path=str(ass_path),
        duration_sec=round(out_dur, 3),
        elapsed_sec=elapsed,
        retries=retries,
    )
