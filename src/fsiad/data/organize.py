"""Physical organization of the raw datasets.

* MVTec AD already has the reference layout; it is verified, not copied.
* VisA is exposed in the same MVTec-style layout under
  ``data/processed/visa_mvtec_layout/<cat>/{train/good,test/<good|bad>,ground_truth/bad}``
  using **hard links** for images (zero additional disk usage on NTFS/ext4) and
  small **binarized 0/255 PNG masks** (VisA masks store {0, 1} or class indices,
  which silently break code that thresholds at 128).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from ..utils.atomic_io import atomic_write
from ..utils.checkpoint import ResumableState
from ..utils.paths import absolute
from .manifest import Sample


def _link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _binarize_mask(src: Path, dst: Path) -> None:
    arr = np.array(Image.open(src))
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    out = Image.fromarray(((arr > 0).astype(np.uint8) * 255))
    atomic_write(dst, lambda fh: out.save(fh, format="PNG"), mode="wb", encoding=None)


def build_visa_mvtec_layout(rows: list[Sample], out_root: str | Path, state_path: str | Path, resume: bool = True, logger=None) -> dict:
    """Create the MVTec-style VisA view. Resumable per category."""
    out_root = absolute(out_root)
    state = ResumableState(absolute(state_path), resume=resume, meta={"task": "visa_mvtec_layout"})
    stats: dict[str, dict[str, int]] = {}
    cats = sorted({r.category for r in rows})
    for cat in cats:
        if state.is_done(cat):
            stats[cat] = state.info(cat)
            continue
        c = {"hardlink": 0, "copy": 0, "exists": 0, "masks": 0}
        for r in (x for x in rows if x.category == cat):
            src = absolute(r.image)
            sub = "good" if r.label == 0 else "bad"
            dst = out_root / cat / r.split / sub / src.name
            c[_link_or_copy(src, dst)] += 1
            if r.label == 1:
                mdst = out_root / cat / "ground_truth" / "bad" / f"{src.stem}_mask.png"
                if not mdst.exists():
                    _binarize_mask(absolute(r.mask), mdst)
                c["masks"] += 1
        state.mark_done(cat, c)
        stats[cat] = c
        if logger:
            logger.info(f"VisA layout {cat}: {c}")
    return stats
