"""Pre-blended 3D .cube LUT engine and contact-sheet preview generator."""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from pro_studio.config import get_data_dir, get_lut_dirs


@dataclass(frozen=True)
class LutInfo:
    name: str
    pack: str
    path: Path


def discover_luts() -> list[LutInfo]:
    found: list[LutInfo] = []
    seen: set[str] = set()
    for base in get_lut_dirs():
        for p in sorted(base.rglob("*.cube")):
            stem = p.stem
            if stem in seen:
                continue
            seen.add(stem)
            rel_parts = p.relative_to(base).parts
            pack = rel_parts[0] if len(rel_parts) > 1 else base.name
            found.append(LutInfo(name=stem, pack=pack, path=p))
    return found


def resolve_lut(name_or_path: Optional[str]) -> Optional[Path]:
    if not name_or_path:
        return None
    p = Path(name_or_path)
    if p.is_file():
        return p.resolve()
    target = name_or_path.lower().removesuffix(".cube")
    for info in discover_luts():
        if info.name.lower() == target or info.name.lower().removesuffix("-srgb") == target:
            return info.path
    return None


def _parse_cube(lut_path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a 3D .cube file into (size, domain_min, domain_max, data[N^3, 3])."""
    size: Optional[int] = None
    dmin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dmax = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    rows: list[list[float]] = []

    for raw in lut_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            continue
        if upper.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        if upper.startswith("DOMAIN_MIN"):
            dmin = np.array([float(x) for x in line.split()[1:4]], dtype=np.float32)
            continue
        if upper.startswith("DOMAIN_MAX"):
            dmax = np.array([float(x) for x in line.split()[1:4]], dtype=np.float32)
            continue
        if upper.startswith("LUT_1D_SIZE"):
            raise ValueError(f"1D LUT not supported: {lut_path}")
        parts = line.split()
        if len(parts) == 3:
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if size is None or len(rows) != size ** 3:
        raise ValueError(f"Invalid 3D .cube file {lut_path}: size={size}, rows={len(rows)}")
    return size, dmin, dmax, np.array(rows, dtype=np.float32)


def preblend_cube(lut_path: Path, strength: float, cache_dir: Optional[Path] = None) -> Path:
    """Pre-blend a 3D .cube LUT with identity in NumPy and cache it on disk.

    Eliminates expensive per-pixel ffmpeg `split + blend=all_expr` evaluation.
    """
    s = max(0.0, min(1.0, float(strength)))
    if s >= 0.995:
        return lut_path

    cdir = cache_dir or (get_data_dir() / "lut_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{lut_path.resolve()}::{s:.3f}".encode()).hexdigest()[:12]
    out_path = cdir / f"{lut_path.stem}_s{int(round(s * 100))}_{key}.cube"
    if out_path.is_file():
        return out_path

    size, dmin, dmax, data = _parse_cube(lut_path)
    # .cube order: R varies fastest, then G, then B
    lin = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(lin, lin, lin, indexing="ij")
    ident = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    ident_scaled = dmin + ident * (dmax - dmin)
    blended = np.clip((1.0 - s) * ident_scaled + s * data, dmin, dmax)

    lines = [
        f'TITLE "{lut_path.stem} strength={s:.2f}"',
        f"LUT_3D_SIZE {size}",
        f"DOMAIN_MIN {dmin[0]:.6f} {dmin[1]:.6f} {dmin[2]:.6f}",
        f"DOMAIN_MAX {dmax[0]:.6f} {dmax[1]:.6f} {dmax[2]:.6f}",
    ]
    for row in blended:
        lines.append(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_lut_preview(
    ref_image: Path,
    out_sheet: Path,
    luts: list[LutInfo],
    strength: float = 0.55,
) -> Path:
    """Render a 3-column labeled PIL preview sheet for candidate LUTs."""
    tmp_dir = out_sheet.parent / f".tmp_{out_sheet.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[str, Optional[Path]]] = [("Original", None)] + [
        (info.name, info.path) for info in luts[:8]
    ]
    tiles: list[Image.Image] = []
    for label, lp in entries:
        tile_p = tmp_dir / f"{label}.png"
        if lp is None:
            vf = "scale=360:640:force_original_aspect_ratio=increase,crop=360:640,format=yuv420p"
        else:
            blended = preblend_cube(lp, strength)
            lut_esc = str(blended.resolve()).replace("\\", "/").replace(":", "\\:")
            vf = f"scale=360:640:force_original_aspect_ratio=increase,crop=360:640,lut3d=file='{lut_esc}':interp=tetrahedral,cas=0.35,vignette=PI/6,format=yuv420p"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(ref_image), "-vf", vf, "-frames:v", "1", str(tile_p)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        im = Image.open(tile_p).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 360, 32], fill=(0, 0, 0))
        draw.text((8, 8), label, fill=(255, 230, 0))
        tiles.append(im)

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (360 * cols, 640 * rows), (12, 12, 12))
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(im, (c * 360, r * 640))
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_sheet, quality=92)
    for f in tmp_dir.glob("*.png"):
        f.unlink(missing_ok=True)
    tmp_dir.rmdir()
    return out_sheet
