"""Half-res YuNet + Norfair + mouth-motion Active Speaker Detection & 4-mode 9:16 layout engine."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from norfair import Detection, Tracker

OUT_W, OUT_H = 1080, 1920


@dataclass
class ShotPlan:
    start: int
    end: int
    layout: str  # "fill", "split_podcast", "split_gaming", "blur_wide"
    cx_frames: list[float]
    left_cx: float = 0.0
    right_cx: float = 0.0
    cam_rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h) for gaming facecam


def _detect_yunet_half(
    detector: cv2.FaceDetectorYN, frame: np.ndarray, src_w: int, src_h: int
) -> list[tuple[float, float, float, float, float]]:
    """Run YuNet on half-resolution frame (4x faster) and scale boxes back."""
    hw, hh = max(64, src_w // 2), max(64, src_h // 2)
    small = cv2.resize(frame, (hw, hh), interpolation=cv2.INTER_AREA)
    _, faces = detector.detect(small)
    if faces is None:
        return []
    sx, sy = src_w / float(hw), src_h / float(hh)
    out: list[tuple[float, float, float, float, float]] = []
    for f in faces:
        x, y, w, h = float(f[0]) * sx, float(f[1]) * sy, float(f[2]) * sx, float(f[3]) * sy
        score = float(f[14])
        cy = y + h / 2.0
        if w >= 24 and h >= 24 and score >= 0.65 and cy < src_h * 0.62:
            out.append((x + w / 2.0, cy, w, h, score))
    return out


def _mouth_energy(
    prev_gray: Optional[np.ndarray],
    cur_gray: np.ndarray,
    cx: float,
    cy: float,
    w: float,
    h: float,
) -> float:
    """Estimate lower-face mouth motion energy between consecutive frames."""
    if prev_gray is None:
        return 0.0
    sh, sw = cur_gray.shape[:2]
    x0 = max(0, int(round(cx - w * 0.30)))
    x1 = min(sw, int(round(cx + w * 0.30)))
    y0 = max(0, int(round(cy + h * 0.05)))
    y1 = min(sh, int(round(cy + h * 0.42)))
    if x1 - x0 < 8 or y1 - y0 < 6:
        return 0.0
    roi_prev = prev_gray[y0:y1, x0:x1]
    roi_cur = cur_gray[y0:y1, x0:x1]
    return float(np.mean(cv2.absdiff(roi_cur, roi_prev)))


def _is_shot_cut(prev_small: np.ndarray, cur_small: np.ndarray) -> bool:
    """Frame-exact cut detector combining HSV color histogram correlation and luminance MAD."""
    luma_mad = float(np.mean(np.abs(cur_small.astype(np.float32) - prev_small.astype(np.float32))))
    if luma_mad > 20.0:
        return True
    prev_hsv = cv2.cvtColor(prev_small, cv2.COLOR_BGR2HSV)
    cur_hsv = cv2.cvtColor(cur_small, cv2.COLOR_BGR2HSV)
    h1 = cv2.calcHist([prev_hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    h2 = cv2.calcHist([cur_hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return corr < 0.72 and luma_mad > 11.0


def _gaussian_smooth_1d(vals: list[float], sigma: float = 12.0) -> list[float]:
    """Zero-phase Gaussian smoothing (no lag, no sticky deadzone lurching)."""
    n = len(vals)
    if n <= 2 or sigma <= 0.1:
        return list(vals)
    rad = max(2, int(round(sigma * 2.5)))
    rad = min(rad, n - 1)
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(np.asarray(vals, dtype=np.float64), (rad, rad), mode="edge")
    return np.convolve(padded, kernel, mode="valid").tolist()


def analyze_video_framing(
    segment_mp4: Path,
    yunet_path: Path,
    requested_layout: str = "auto",
    content_mode: str = "podcast",
    camera_mode: str = "tripod",
) -> tuple[float, int, int, int, list[ShotPlan], dict[str, int]]:
    """Two-pass shot segmentation + half-res YuNet + Norfair + mouth-motion ASD."""
    cap = cv2.VideoCapture(str(segment_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop_w = int(round(src_h * 9 / 16))
    if crop_w % 2 == 1:
        crop_w -= 1

    hw, hh = max(64, src_w // 2), max(64, src_h // 2)
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (hw, hh), 0.65, 0.3, 10)

    detect_every = 6  # ~5 fps sampling on 30fps video
    prev_small = None
    prev_gray = None
    shots_raw: list[dict] = [{"start": 0, "samples": []}]
    fi = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90))
        if prev_small is not None and (fi - shots_raw[-1]["start"]) >= 8:
            if _is_shot_cut(prev_small, small):
                shots_raw[-1]["end"] = fi
                shots_raw.append({"start": fi, "samples": []})
                prev_gray = None
        prev_small = small

        cur_shot = shots_raw[-1]
        rel = fi - cur_shot["start"]
        if rel == 0 or rel % detect_every == 0:
            cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = _detect_yunet_half(detector, frame, src_w, src_h)
            energies = [
                _mouth_energy(prev_gray, cur_gray, cx, cy, w, h)
                for (cx, cy, w, h, _) in faces
            ]
            cur_shot["samples"].append((fi, faces, energies))
            prev_gray = cur_gray
        fi += 1

    cap.release()
    total_frames = fi
    if shots_raw:
        shots_raw[-1]["end"] = total_frames

    plans: list[ShotPlan] = []
    wide_shots = 0

    for sh in shots_raw:
        s0, s1 = sh["start"], sh["end"]
        samples = sh["samples"]
        if s1 <= s0:
            continue

        # Detect genuine 2-speaker wide shots
        wide_pairs: list[tuple[float, float]] = []
        for _, faces, _ in samples:
            conf = [f for f in faces if f[4] >= 0.72 and f[1] < src_h * 0.56 and f[3] < src_h * 0.24]
            if len(conf) >= 2:
                conf_sorted = sorted(conf, key=lambda f: f[0])
                hs = [conf_sorted[0][3], conf_sorted[-1][3]]
                if (conf_sorted[-1][0] - conf_sorted[0][0] > crop_w * 0.72) and (min(hs) / max(hs) >= 0.55):
                    wide_pairs.append((conf_sorted[0][0], conf_sorted[-1][0]))

        is_wide = bool(samples) and (len(wide_pairs) / len(samples) >= 0.35)
        if is_wide:
            med_lx = float(np.median([p[0] for p in wide_pairs]))
            med_rx = float(np.median([p[1] for p in wide_pairs]))
            if not (med_lx < src_w * 0.45 and med_rx > src_w * 0.55):
                is_wide = False

        # Gaming split detection / override
        if requested_layout == "split_gaming" or (requested_layout == "auto" and content_mode == "gaming"):
            all_faces = [f for _, flist, _ in samples for f in flist]
            if all_faces:
                med_x = float(np.median([f[0] for f in all_faces]))
                med_y = float(np.median([f[1] for f in all_faces]))
                cam_w = max(crop_w, int(round(src_w * 0.28)))
                cam_h = max(120, int(round(src_h * 0.34)))
                cx0 = max(0, min(src_w - cam_w, int(round(med_x - cam_w / 2))))
                cy0 = max(0, min(src_h - cam_h, int(round(med_y - cam_h / 2))))
                plans.append(
                    ShotPlan(
                        start=s0,
                        end=s1,
                        layout="split_gaming",
                        cx_frames=[med_x] * (s1 - s0),
                        cam_rect=(cx0, cy0, cam_w, cam_h),
                    )
                )
                continue

        if is_wide and requested_layout in ("auto", "split_podcast", "blur_wide"):
            wide_shots += 1
            if requested_layout == "blur_wide":
                plans.append(
                    ShotPlan(start=s0, end=s1, layout="blur_wide", cx_frames=[src_w / 2.0] * (s1 - s0))
                )
            else:
                lx = float(np.median([p[0] for p in wide_pairs]))
                rx = float(np.median([p[1] for p in wide_pairs]))
                plans.append(
                    ShotPlan(
                        start=s0,
                        end=s1,
                        layout="split_podcast",
                        cx_frames=[src_w / 2.0] * (s1 - s0),
                        left_cx=lx,
                        right_cx=rx,
                    )
                )
            continue

        # Single-speaker / ASD fill mode with Norfair tracking
        tracker = Tracker(distance_function="mean_euclidean", distance_threshold=110)
        sample_cx: list[tuple[int, float]] = []
        for s_fi, faces, energies in samples:
            dets = [
                Detection(
                    points=np.array([[cx, cy]]),
                    scores=np.array([score * w * h * (1.0 + 0.35 * min(en, 12.0))]),
                )
                for (cx, cy, w, h, score), en in zip(faces, energies)
            ]
            tracked = tracker.update(detections=dets)
            target_cx = None
            if tracked:
                best = max(
                    tracked,
                    key=lambda t: (
                        float(t.last_detection.scores[0])
                        if t.last_detection is not None and t.last_detection.scores is not None
                        else 0.0
                    ),
                )
                target_cx = float(best.estimate[0][0])
            elif faces:
                best_idx = max(
                    range(len(faces)),
                    key=lambda idx: faces[idx][4] * faces[idx][2] * faces[idx][3] * (1.0 + 0.35 * min(energies[idx], 12.0)),
                )
                target_cx = faces[best_idx][0]
            if target_cx is not None:
                sample_cx.append((s_fi, target_cx))

        if not sample_cx:
            cxs = [src_w / 2.0] * (s1 - s0)
        else:
            xs_idx = [p[0] for p in sample_cx]
            xs_val = [p[1] for p in sample_cx]
            raw_cxs = [float(np.interp(k, xs_idx, xs_val)) for k in range(s0, s1)]
            if camera_mode in ("tripod", "opus_punch"):
                med_cx = float(np.median(raw_cxs))
                max_dev = max(abs(x - med_cx) for x in raw_cxs)
                if max_dev <= crop_w * 0.18:
                    cxs = [med_cx] * (s1 - s0)
                else:
                    cxs = _gaussian_smooth_1d(raw_cxs, sigma=14.0)
            else:
                # "gimbal": continuous zero-phase Gaussian smooth trajectory
                cxs = _gaussian_smooth_1d(raw_cxs, sigma=12.0)

        plans.append(ShotPlan(start=s0, end=s1, layout="fill", cx_frames=cxs))

    stats = {
        "frames": total_frames,
        "shots": len(plans),
        "wide_shots": wide_shots,
    }
    return fps, src_w, src_h, crop_w, plans, stats


def render_frame_with_layout(
    frame: np.ndarray,
    shot: ShotPlan,
    rel_idx: int,
    src_w: int,
    src_h: int,
    crop_w: int,
    zoom_factor: float = 1.0,
    out_w: int = OUT_W,
    out_h: int = OUT_H,
) -> np.ndarray:
    """Produce an out_w x out_h BGR frame for the shot's chosen layout + optional beat jump-zoom."""
    if shot.layout == "split_podcast":
        div = max(2, int(round(4 * out_h / OUT_H)))
        panel_h = (out_h - div) // 2
        # Tight speaker crop (~1.35x portrait crop width, capped at half frame) so panels never overlap
        panel_src_w = min(src_w // 2, int(round(crop_w * 1.35)))
        panel_src_h = min(src_h, int(round(panel_src_w * panel_h / out_w)))
        y0 = max(0, int(round((src_h - panel_src_h) * 0.25)))
        max_px = max(0, src_w - panel_src_w)
        lx0 = max(0, min(max_px, int(round(shot.left_cx - panel_src_w / 2.0))))
        rx0 = max(0, min(max_px, int(round(shot.right_cx - panel_src_w / 2.0))))
        top = cv2.resize(frame[y0 : y0 + panel_src_h, lx0 : lx0 + panel_src_w], (out_w, panel_h), interpolation=cv2.INTER_LANCZOS4)
        bot = cv2.resize(frame[y0 : y0 + panel_src_h, rx0 : rx0 + panel_src_w], (out_w, panel_h), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[:panel_h, :] = top
        canvas[panel_h + div : panel_h + div + panel_h, :] = bot
        return canvas

    if shot.layout == "split_gaming":
        top_h = int(round(out_h * 0.35))
        div = max(2, int(round(4 * out_h / OUT_H)))
        bot_h = out_h - top_h - div
        cx0, cy0, cw, ch = shot.cam_rect
        cam_crop = frame[cy0 : cy0 + ch, cx0 : cx0 + cw]
        top = cv2.resize(cam_crop, (out_w, top_h), interpolation=cv2.INTER_LANCZOS4)
        game_w = min(src_w, int(round(src_h * out_w / bot_h)))
        gx0 = max(0, (src_w - game_w) // 2)
        bot = cv2.resize(frame[:, gx0 : gx0 + game_w], (out_w, bot_h), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[:top_h, :] = top
        canvas[top_h + div :, :] = bot
        return canvas

    if shot.layout == "blur_wide":
        bg = cv2.resize(frame, (int(round(src_w * out_h / src_h)), out_h), interpolation=cv2.INTER_LINEAR)
        bx0 = max(0, (bg.shape[1] - out_w) // 2)
        bg = bg[:, bx0 : bx0 + out_w]
        bg = cv2.GaussianBlur(bg, (31, 31), 0)
        bg = (bg * 0.45).astype(np.uint8)
        fg_h = int(round(src_h * out_w / src_w))
        fg = cv2.resize(frame, (out_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
        y0 = (out_h - fg_h) // 2
        bg[y0 : y0 + fg_h, :] = fg
        return bg

    # Default: "fill" with sub-pixel float crop (supports crisp beat jump-zoom without zoompan jitter)
    cx = shot.cx_frames[min(rel_idx, len(shot.cx_frames) - 1)]
    eff_w = crop_w / max(1.0, zoom_factor)
    eff_h = src_h / max(1.0, zoom_factor)
    x0 = max(0.0, min(float(src_w) - eff_w, cx - eff_w / 2.0))
    y0 = max(0.0, (float(src_h) - eff_h) * 0.35)
    sx = out_w / eff_w
    sy = out_h / eff_h
    M = np.array([[sx, 0.0, -x0 * sx], [0.0, sy, -y0 * sy]], dtype=np.float32)
    return cv2.warpAffine(frame, M, (out_w, out_h), flags=cv2.INTER_LANCZOS4)
