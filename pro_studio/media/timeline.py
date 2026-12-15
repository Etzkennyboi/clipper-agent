"""Canonical TimelineMap for silence/pause jump-cutting without A/V or caption drift."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from pro_studio.state import TimelineInterval, WordToken


@dataclass
class TimelineMap:
    intervals: list[TimelineInterval]
    src_duration: float
    dst_duration: float

    @classmethod
    def from_words(
        cls,
        words: list[WordToken],
        src_duration: float,
        min_gap: float = 0.65,
        keep_gap: float = 0.18,
        speech_pad: float = 0.14,
    ) -> "TimelineMap":
        """Collapse silences > min_gap down to keep_gap while preserving natural speech padding."""
        if not words or src_duration <= 0:
            iv = TimelineInterval(src_start=0.0, src_end=max(0.1, src_duration), dst_start=0.0, dst_end=max(0.1, src_duration))
            return cls(intervals=[iv], src_duration=src_duration, dst_duration=iv.dst_end)

        raw_spans: list[list[float]] = []
        for w in words:
            s = max(0.0, w.start - speech_pad)
            e = min(src_duration, max(s + 0.05, w.end + speech_pad))
            if not raw_spans:
                raw_spans.append([s, e])
            else:
                gap = s - raw_spans[-1][1]
                if gap <= min_gap:
                    raw_spans[-1][1] = max(raw_spans[-1][1], e)
                else:
                    # Leave half of keep_gap on the tail/head of adjacent speech spans
                    pad_each = keep_gap / 2.0
                    raw_spans[-1][1] = min(src_duration, raw_spans[-1][1] + pad_each)
                    raw_spans.append([max(raw_spans[-1][1], s - pad_each), e])

        # Ensure clip starts cleanly at 0 if first word is near 0
        if raw_spans and raw_spans[0][0] <= 0.35:
            raw_spans[0][0] = 0.0
        if raw_spans and src_duration - raw_spans[-1][1] <= 0.35:
            raw_spans[-1][1] = src_duration

        intervals: list[TimelineInterval] = []
        cur_dst = 0.0
        for s, e in raw_spans:
            dur = round(e - s, 4)
            if dur < 0.08:
                continue
            intervals.append(
                TimelineInterval(
                    src_start=round(s, 4),
                    src_end=round(e, 4),
                    dst_start=round(cur_dst, 4),
                    dst_end=round(cur_dst + dur, 4),
                )
            )
            cur_dst += dur

        if not intervals:
            iv = TimelineInterval(src_start=0.0, src_end=src_duration, dst_start=0.0, dst_end=src_duration)
            return cls(intervals=[iv], src_duration=src_duration, dst_duration=src_duration)

        return cls(intervals=intervals, src_duration=src_duration, dst_duration=round(cur_dst, 4))

    def map_time(self, src_t: float) -> float:
        for iv in self.intervals:
            if src_t <= iv.src_start:
                return iv.dst_start
            if iv.src_start <= src_t <= iv.src_end:
                return round(iv.dst_start + (src_t - iv.src_start), 4)
        return self.dst_duration

    def remap_words(self, words: list[WordToken]) -> list[WordToken]:
        out: list[WordToken] = []
        for w in words:
            ns = self.map_time(w.start)
            ne = max(ns + 0.04, self.map_time(w.end))
            out.append(WordToken(start=ns, end=ne, text=w.text))
        return out


def apply_timeline_cut(src_mp4: Path, dst_mp4: Path, tmap: TimelineMap) -> Path:
    """Cut & concat video + audio with a single ffmpeg filter_complex to keep A/V synced."""
    if len(tmap.intervals) == 1 and tmap.intervals[0].src_start == 0.0 and abs(tmap.intervals[0].src_end - tmap.src_duration) < 0.05:
        if src_mp4.resolve() != dst_mp4.resolve():
            import shutil

            shutil.copy2(src_mp4, dst_mp4)
        return dst_mp4

    parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, iv in enumerate(tmap.intervals):
        parts.append(
            f"[0:v]trim=start={iv.src_start:.4f}:end={iv.src_end:.4f},setpts=PTS-STARTPTS[v{idx}];"
            f"[0:a]atrim=start={iv.src_start:.4f}:end={iv.src_end:.4f},asetpts=PTS-STARTPTS[a{idx}]"
        )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    n = len(tmap.intervals)
    filter_complex = ";".join(parts) + ";" + "".join(concat_inputs) + f"concat=n={n}:v=1:a=1[outv][outa]"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_mp4),
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        "[outa]",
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
