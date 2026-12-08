"""Integrity audit of the organized datasets.

Checks per category: file existence, decodability (PIL ``verify``), image
resolutions, one mask per anomalous test image, mask/image size agreement,
mask non-emptiness and binarity, defect-type histogram, anomalous-area
statistics, and agreement with published reference counts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..utils.checkpoint import ResumableState
from ..utils.paths import absolute
from .manifest import Sample


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        return im.size  # (W, H)


def audit_category(rows: list[Sample]) -> dict:
    res: dict = {
        "train_normal": 0, "test_normal": 0, "test_anomalous": 0,
        "defect_types": Counter(), "image_sizes": Counter(), "issues": [],
        "mask_area_frac": [], "masks_checked": 0, "multilevel_masks": 0,
    }
    for r in rows:
        p = absolute(r.image)
        if not p.exists():
            res["issues"].append(f"missing image {r.image}")
            continue
        try:
            w, h = _image_size(p)
        except Exception as e:  # noqa: BLE001 - any decode failure is an audit finding
            res["issues"].append(f"corrupt image {r.image}: {e}")
            continue
        res["image_sizes"][f"{w}x{h}"] += 1
        if r.split == "train":
            if r.label != 0:
                res["issues"].append(f"anomalous image in train split {r.image}")
            res["train_normal"] += 1
            continue
        if r.label == 0:
            res["test_normal"] += 1
            continue
        res["test_anomalous"] += 1
        res["defect_types"][r.defect_type] += 1
        if not r.mask:
            res["issues"].append(f"no mask for anomalous image {r.image}")
            continue
        mp = absolute(r.mask)
        if not mp.exists():
            res["issues"].append(f"missing mask {r.mask}")
            continue
        m = np.array(Image.open(mp))
        if m.ndim == 3:
            m = m.max(axis=2)
        res["masks_checked"] += 1
        if (m.shape[1], m.shape[0]) != (w, h):
            res["issues"].append(f"mask size {m.shape[::-1]} != image size {(w, h)} for {r.image}")
        frac = float((m > 0).mean())
        if frac == 0.0:
            res["issues"].append(f"empty mask {r.mask}")
        res["mask_area_frac"].append(frac)
        # Multi-level masks (VisA encodes separate defect instances with distinct small integers) are a
        # format property, not a defect: loaders binarize with (mask > 0). Recorded as a note, not an issue.
        if len(np.unique(m)) > 2:
            res["multilevel_masks"] = res.get("multilevel_masks", 0) + 1
    a = np.array(res.pop("mask_area_frac") or [np.nan])
    res["mask_area_pct"] = {
        "min": float(np.nanmin(a) * 100), "median": float(np.nanmedian(a) * 100),
        "max": float(np.nanmax(a) * 100), "lt_1pct": int(np.sum(a < 0.01)),
    }
    res["defect_types"] = dict(sorted(res["defect_types"].items()))
    res["image_sizes"] = dict(res["image_sizes"].most_common())
    return res


def audit_dataset(rows: list[Sample], state_path: str | Path, resume: bool = True, logger=None) -> dict:
    by_cat: dict[str, list[Sample]] = defaultdict(list)
    for r in rows:
        by_cat[r.category].append(r)
    state = ResumableState(absolute(state_path), resume=resume, meta={"task": "dataset_audit"})
    out = {}
    for cat in sorted(by_cat):
        if state.is_done(cat):
            out[cat] = state.info(cat)
            continue
        out[cat] = audit_category(by_cat[cat])
        out[cat]["group"] = by_cat[cat][0].group
        state.mark_done(cat, out[cat])
        if logger:
            c = out[cat]
            logger.info(f"audit {rows[0].dataset}/{cat}: train={c['train_normal']} test_n={c['test_normal']} "
                        f"test_a={c['test_anomalous']} issues={len(c['issues'])}")
    return out


def defect_size_stats(rows: list[Sample], state_path: str | Path, resume: bool = True) -> dict:
    """Per anomalous test image: total defect area fraction and the area fraction of every 8-connected
    region (the unit of the pre-registered P3 size bins). Dataset characterization only; resumable per category."""
    from scipy import ndimage

    struct = np.ones((3, 3), dtype=bool)
    state = ResumableState(absolute(state_path), resume=resume, meta={"task": "defect_size_stats"})
    out: dict = {}
    cats = sorted({r.category for r in rows})
    for cat in cats:
        if state.is_done(cat):
            out[cat] = state.info(cat)
            continue
        imgs = []
        for r in (x for x in rows if x.category == cat and x.split == "test" and x.label == 1 and x.mask):
            m = np.array(Image.open(absolute(r.mask)))
            m = (m.max(axis=2) if m.ndim == 3 else m) > 0
            lab, n = ndimage.label(m, structure=struct)
            sizes = np.bincount(lab.ravel())[1:] / m.size
            imgs.append({"image": r.image, "defect_type": r.defect_type, "total_frac": float(m.mean()),
                         "region_fracs": [float(x) for x in sizes]})
        out[cat] = {"group": next(x.group for x in rows if x.category == cat), "images": imgs}
        state.mark_done(cat, out[cat])
    return out


def compare_reference(audit: dict, reference: dict[str, list[int]]) -> list[str]:
    mism = []
    for cat, ref in reference.items():
        got = [audit[cat]["train_normal"], audit[cat]["test_normal"], audit[cat]["test_anomalous"]]
        if got != list(ref):
            mism.append(f"{cat}: observed {got} vs reference {ref}")
    return mism
