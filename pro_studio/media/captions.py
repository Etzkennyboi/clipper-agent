"""Brand caption templates (bolt, hormozi, minimal, cinema), profanity mask, zero-overlap ASS."""
from __future__ import annotations

import re
from pathlib import Path

import pysubs2

from pro_studio.state import WordToken

OUT_W, OUT_H = 1080, 1920

PROFANITY_PATTERNS = [
    (re.compile(r"\bshitloads\b", re.IGNORECASE), "sh*tloads"),
    (re.compile(r"\bshitload\b", re.IGNORECASE), "sh*tload"),
    (re.compile(r"\bshit\b", re.IGNORECASE), "sh*t"),
    (re.compile(r"\bmasturbation\b", re.IGNORECASE), "m*sturbation"),
    (re.compile(r"\bfucking\b", re.IGNORECASE), "f*cking"),
    (re.compile(r"\bfuck\b", re.IGNORECASE), "f*ck"),
    (re.compile(r"\bbitch\b", re.IGNORECASE), "b*tch"),
]


def mask_profanity(text: str) -> str:
    for pat, repl in PROFANITY_PATTERNS:
        text = pat.sub(repl, text)
    return text


def wrap_hook(text: str, max_chars: int = 27) -> str:
    words = text.strip().split()
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add_len = len(w) + (1 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add_len
    if cur:
        lines.append(" ".join(cur))
    return r"\N".join(lines)


def _style_for_preset(preset: str) -> tuple[pysubs2.SSAStyle, str, int]:
    """Return (Caption SSAStyle, active_word_ass_tag, chunk_max_words)."""
    if preset == "bolt":
        style = pysubs2.SSAStyle(
            fontname="Poppins ExtraBold",
            fontsize=96,
            bold=False,
            primarycolor=pysubs2.Color(255, 255, 255, 0),
            outlinecolor=pysubs2.Color(0, 0, 0, 255),
            backcolor=pysubs2.Color(0, 0, 0, 255),
            borderstyle=1,
            outline=0.0,
            shadow=0.0,
            alignment=pysubs2.Alignment.BOTTOM_CENTER,
            marginl=60,
            marginr=60,
            marginv=740,
        )
        return style, r"{\c&H00FFFFFF&\blur0.4}", 3

    if preset == "minimal":
        style = pysubs2.SSAStyle(
            fontname="Arial",
            fontsize=54,
            bold=False,
            primarycolor=pysubs2.Color(245, 245, 245, 0),
            outlinecolor=pysubs2.Color(0, 0, 0, 0),
            backcolor=pysubs2.Color(0, 0, 0, 150),
            borderstyle=1,
            outline=3.0,
            shadow=1.0,
            alignment=pysubs2.Alignment.BOTTOM_CENTER,
            marginl=70,
            marginr=70,
            marginv=240,
        )
        return style, r"{\b1\c&H00FFFFFF&}", 4

    if preset == "cinema":
        style = pysubs2.SSAStyle(
            fontname="Georgia",
            fontsize=58,
            bold=True,
            primarycolor=pysubs2.Color(235, 230, 215, 0),
            outlinecolor=pysubs2.Color(10, 10, 10, 0),
            backcolor=pysubs2.Color(0, 0, 0, 160),
            borderstyle=1,
            outline=3.5,
            shadow=2.0,
            alignment=pysubs2.Alignment.BOTTOM_CENTER,
            marginl=80,
            marginr=80,
            marginv=220,
        )
        return style, r"{\c&H0080D4FF&}", 4

    # Default: "hormozi" bold yellow active pop-up + green keyword/number emphasis
    style = pysubs2.SSAStyle(
        fontname="Arial",
        fontsize=66,
        bold=True,
        primarycolor=pysubs2.Color(255, 255, 255, 0),
        outlinecolor=pysubs2.Color(0, 0, 0, 0),
        backcolor=pysubs2.Color(0, 0, 0, 165),
        borderstyle=1,
        outline=4.5,
        shadow=2.5,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=60,
        marginr=60,
        marginv=205,
    )
    return style, r"{\c&H0000EAFF&\fscx108\fscy108}", 3


_NUM_OR_MONEY_RE = re.compile(r"^\$?\d[\d,\.]*[kmbKMB%]?$")
_POWER_WORDS = frozenset({
    "million", "billion", "thousand", "never", "always", "secret", "truth",
    "shortcut", "shortcuts", "leverage", "money", "everything", "nothing",
    "impossible", "reality", "hack", "productivity", "channel", "zero",
    "hundred", "survive", "quit", "perfect",
})
_DANGLING_WORDS = frozenset({
    "to", "in", "of", "the", "a", "an", "is", "are", "for", "and", "or", "but",
    "with", "on", "at", "that", "as", "my", "your", "his", "her", "when",
    "while", "because", "they", "i", "we", "you", "if",
})


def _clean_stutters(words: list[WordToken]) -> list[WordToken]:
    """Collapse consecutive verbal stutters ('who's who's', 'I'm gonna I'm gonna') before captions."""
    if not words:
        return []
    cleaned: list[WordToken] = []
    i = 0
    n = len(words)
    while i < n:
        w = words[i]
        norm = re.sub(r"[^a-z0-9']", "", w.text.lower())
        # Collapse repeated bigram: A B A B -> A B
        if (
            len(cleaned) >= 2
            and i + 1 < n
            and norm == re.sub(r"[^a-z0-9']", "", cleaned[-2].text.lower())
            and re.sub(r"[^a-z0-9']", "", words[i + 1].text.lower()) == re.sub(r"[^a-z0-9']", "", cleaned[-1].text.lower())
            and (w.start - cleaned[-1].end) <= 0.6
        ):
            cleaned[-1] = WordToken(start=cleaned[-1].start, end=words[i + 1].end, text=cleaned[-1].text)
            i += 2
            continue
        # Collapse repeated single word: A A -> A
        if (
            cleaned
            and norm
            and norm == re.sub(r"[^a-z0-9']", "", cleaned[-1].text.lower())
            and (w.start - cleaned[-1].end) <= 0.5
        ):
            cleaned[-1] = WordToken(start=cleaned[-1].start, end=w.end, text=cleaned[-1].text)
            i += 1
            continue
        cleaned.append(w)
        i += 1
    return cleaned


def _is_keyword(token: str) -> bool:
    clean = re.sub(r"[^a-zA-Z0-9$%.,]", "", token)
    if not clean:
        return False
    if _NUM_OR_MONEY_RE.match(clean):
        return True
    return clean.lower().rstrip(".,!?;:") in _POWER_WORDS


def build_ass_file(
    words: list[WordToken],
    hook_text: str,
    ass_path: Path,
    preset: str = "bolt",
) -> Path:
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(OUT_W)
    subs.info["PlayResY"] = str(OUT_H)
    subs.info["ScaledBorderAndShadow"] = "yes"

    cap_style, active_tag, max_words = _style_for_preset(preset)
    subs.styles["Caption"] = cap_style
    if preset == "bolt":
        subs.styles["CaptionShadow"] = pysubs2.SSAStyle(
            fontname=cap_style.fontname,
            fontsize=cap_style.fontsize,
            bold=False,
            primarycolor=pysubs2.Color(0, 0, 0, 120),
            outlinecolor=pysubs2.Color(0, 0, 0, 120),
            backcolor=pysubs2.Color(0, 0, 0, 140),
            borderstyle=1,
            outline=6.0,
            shadow=4.0,
            alignment=cap_style.alignment,
            marginl=cap_style.marginl,
            marginr=cap_style.marginr,
            marginv=cap_style.marginv,
        )
        subs.styles["CaptionGlow"] = pysubs2.SSAStyle(
            fontname=cap_style.fontname,
            fontsize=cap_style.fontsize,
            bold=False,
            primarycolor=pysubs2.Color(255, 255, 255, 65),
            outlinecolor=pysubs2.Color(255, 255, 255, 65),
            backcolor=pysubs2.Color(0, 0, 0, 255),
            borderstyle=1,
            outline=5.5,
            shadow=0.0,
            alignment=cap_style.alignment,
            marginl=cap_style.marginl,
            marginr=cap_style.marginr,
            marginv=cap_style.marginv,
        )
    else:
        subs.styles["Hook"] = pysubs2.SSAStyle(
            fontname="Arial",
            fontsize=44,
            bold=True,
            primarycolor=pysubs2.Color(255, 255, 255, 0),
            outlinecolor=pysubs2.Color(0, 0, 0, 0),
            backcolor=pysubs2.Color(15, 15, 15, 190),
            borderstyle=3,
            outline=14.0,
            shadow=0.0,
            alignment=pysubs2.Alignment.TOP_CENTER,
            marginl=60,
            marginr=60,
            marginv=110,
        )

    if hook_text.strip() and preset != "bolt":
        h_txt = wrap_hook(mask_profanity(hook_text), max_chars=27)
        subs.events.append(
            pysubs2.SSAEvent(
                start=0,
                end=2800,
                style="Hook",
                text=r"{\fad(180,320)}" + h_txt,
            )
        )

    words = _clean_stutters(words)
    chunks: list[list[WordToken]] = []
    cur: list[WordToken] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            prev_txt = cur[-1].text
            cur_chars = sum(len(x.text) for x in cur) + max(0, len(cur) - 1)
            if (
                gap > 0.35
                or prev_txt.endswith((".", "?", "!"))
                or ((preset == "bolt" or len(cur) >= 2) and prev_txt.endswith((",", ";", ":")))
                or len(cur) >= max_words
                or (preset == "bolt" and cur_chars + 1 + len(w.text) > 22)
            ):
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)

    if preset == "bolt" and len(chunks) > 1:
        balanced: list[list[WordToken]] = []
        carry: list[WordToken] = []
        for idx, raw_ch in enumerate(chunks):
            ch = carry + list(raw_ch)
            carry = []
            while len(ch) > max_words:
                balanced.append(ch[:max_words])
                ch = ch[max_words:]
            has_next = idx + 1 < len(chunks)
            if has_next and len(ch) >= 2:
                last_w = ch[-1].text
                clean_last = re.sub(r"[^a-zA-Z']", "", last_w).lower()
                if (
                    not last_w.endswith((".", "?", "!", ",", ";", ":"))
                    and clean_last in _DANGLING_WORDS
                    and (chunks[idx + 1][0].start - ch[-1].end) <= 0.35
                ):
                    carry = [ch.pop()]
            balanced.append(ch)
        if carry:
            balanced.append(carry)
        chunks = [c for c in balanced if c]

    reset_tag = r"{\rCaption}"
    caption_events: list[pysubs2.SSAEvent] = []
    for c_idx, chunk in enumerate(chunks):
        next_chunk_ms = (
            int(round(chunks[c_idx + 1][0].start * 1000)) if c_idx + 1 < len(chunks) else None
        )
        for active_idx, w in enumerate(chunk):
            s_ms = max(0, int(round(w.start * 1000)))
            if active_idx + 1 < len(chunk):
                e_ms = max(s_ms + 50, int(round(chunk[active_idx + 1].start * 1000)))
            else:
                e_ms = max(s_ms + 80, int(round(w.end * 1000)))
                if next_chunk_ms is not None and next_chunk_ms > s_ms + 40:
                    e_ms = min(e_ms, next_chunk_ms)

            parts = []
            for j, cw in enumerate(chunk):
                safe = mask_profanity(cw.text).replace("{", "").replace("}", "")
                if preset == "bolt":
                    safe = safe.upper()
                    is_kw = _is_keyword(safe)
                    if j == active_idx and is_kw:
                        parts.append(r"{\c&H0018C5F5&\blur0.5}" + safe + reset_tag)
                    elif j == active_idx:
                        parts.append(active_tag + safe + reset_tag)
                    elif is_kw:
                        parts.append(r"{\c&H0018C5F5&\blur0.5}" + safe + reset_tag)
                    else:
                        parts.append(r"{\blur0.4}" + safe + reset_tag)
                elif j == active_idx:
                    parts.append(active_tag + safe + reset_tag)
                elif preset == "hormozi" and _is_keyword(safe):
                    parts.append(r"{\c&H0066FF22&}" + safe + reset_tag)
                else:
                    parts.append(safe)
            caption_events.append(
                pysubs2.SSAEvent(
                    start=s_ms,
                    end=e_ms,
                    style="Caption",
                    text=" ".join(parts),
                )
            )

    # Strict monotonic non-overlapping clamp
    caption_events.sort(key=lambda ev: (ev.start, ev.end))
    for i in range(len(caption_events) - 1):
        if caption_events[i].end > caption_events[i + 1].start:
            if caption_events[i + 1].start >= caption_events[i].start + 40:
                caption_events[i].end = caption_events[i + 1].start
            else:
                caption_events[i].end = caption_events[i].start + 40
                caption_events[i + 1].start = caption_events[i].end
                if caption_events[i + 1].end < caption_events[i + 1].start + 40:
                    caption_events[i + 1].end = caption_events[i + 1].start + 40

    if preset == "bolt":
        shadow_events: list[pysubs2.SSAEvent] = []
        glow_events: list[pysubs2.SSAEvent] = []
        glow_reset = r"{\rCaptionGlow}"
        for ev in caption_events:
            ev.layer = 2
            plain_words = re.sub(r"\{[^}]*\}", "", ev.text).split()
            shadow_events.append(
                pysubs2.SSAEvent(
                    start=ev.start,
                    end=ev.end,
                    layer=0,
                    style="CaptionShadow",
                    text=r"{\blur16}" + " ".join(plain_words),
                )
            )
            g_parts = []
            for pw in plain_words:
                if _is_keyword(pw):
                    g_parts.append(r"{\1c&H0018C5F5&\3c&H0018C5F5&\blur12}" + pw + glow_reset)
                else:
                    g_parts.append(r"{\blur11}" + pw + glow_reset)
            glow_events.append(
                pysubs2.SSAEvent(
                    start=ev.start,
                    end=ev.end,
                    layer=1,
                    style="CaptionGlow",
                    text=" ".join(g_parts),
                )
            )
        subs.events.extend(shadow_events)
        subs.events.extend(glow_events)

    subs.events.extend(caption_events)
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(ass_path))
    return ass_path
