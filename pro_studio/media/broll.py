"""Optional keyword-matched B-roll cutaway resolver (local folder or Pexels API)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pro_studio.config import get_data_dir


def resolve_broll(keyword: Optional[str]) -> Optional[Path]:
    """Find a local B-roll video matching keyword under DATA_DIR/broll/ (or download via Pexels if configured).

    Returns None immediately when no B-roll is configured, never blocking the pipeline.
    """
    if not keyword:
        return None
    broll_dir = get_data_dir() / "broll"
    if broll_dir.is_dir():
        kw_tokens = [t.lower() for t in keyword.split() if len(t) > 2]
        for p in sorted(broll_dir.glob("*.mp4")):
            stem = p.stem.lower()
            if any(t in stem for t in kw_tokens):
                return p

    api_key = os.getenv("PEXELS_API_KEY", "").strip()
    if not api_key:
        return None

    try:
        import httpx

        broll_dir.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(
            "https://api.pexels.com/videos/search",
            params={"query": keyword, "per_page": 1, "orientation": "portrait"},
            headers={"Authorization": api_key},
            timeout=10.0,
        )
        resp.raise_for_status()
        videos = resp.json().get("videos") or []
        if not videos:
            return None
        files = videos[0].get("video_files") or []
        hd = [f for f in files if (f.get("height") or 0) >= 720] or files
        if not hd:
            return None
        url = hd[0]["link"]
        out_p = broll_dir / f"{keyword.replace(' ', '_').lower()[:32]}.mp4"
        with httpx.stream("GET", url, timeout=20.0) as r:
            r.raise_for_status()
            with out_p.open("wb") as fp:
                for chunk in r.iter_bytes():
                    fp.write(chunk)
        return out_p if out_p.is_file() else None
    except Exception:
        return None
