"""Defect-size-stratified and defect-type metrics (P3 analysis axis; pre-registration Section 6.3).

Regions (8-connected ground-truth components) are binned by area as a fraction of the image area.
Bin-wise AUPRO averages per-region overlap over the regions of a bin with the FPR from all
non-defect pixels; bin-wise P-AUROC uses the bin's region pixels as positives and all non-defect
pixels as negatives. Image-level stratification bins anomalous images by total defect area.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from .core import PixelStats, aupro_from_stats, pixel_auroc_from_stats

SIZE_BINS: tuple[tuple[str, float, float], ...] = (("<0.1%", 0.0, 0.001), ("0.1-1%", 0.001, 0.01), (">1%", 0.01, 1.0 + 1e-12))


def size_bin_of(frac: float) -> str:
    for name, lo, hi in SIZE_BINS:
        if lo <= frac < hi:
            return name
    raise ValueError(f"area fraction out of range: {frac}")


def stratified_pixel_metrics(st: PixelStats, fpr_limit: float = 0.3) -> dict[str, dict]:
    out = {}
    for name, lo, hi in SIZE_BINS:
        sel = (st.region_frac >= lo) & (st.region_frac < hi)
        n = int(sel.sum())
        out[name] = {"n_regions": n,
                     "aupro": aupro_from_stats(st, fpr_limit, sel) if n else float("nan"),
                     "pixel_auroc": pixel_auroc_from_stats(st, sel) if n else float("nan")}
    return out


def stratified_image_auroc(labels: Sequence[int], scores: Sequence[float], defect_fracs: Sequence[float]) -> dict[str, dict]:
    """I-AUROC of all normal images vs the anomalous images whose total defect area falls in each bin."""
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, float)
    f = np.asarray(defect_fracs, float)
    normal = y == 0
    out = {}
    for name, lo, hi in SIZE_BINS:
        anom = (y == 1) & (f >= lo) & (f < hi)
        n = int(anom.sum())
        sel = normal | anom
        out[name] = {"n_anomalous": n,
                     "image_auroc": float(roc_auc_score(y[sel], s[sel])) if n and normal.any() else float("nan")}
    return out


def defect_type_auroc(labels: Sequence[int], scores: Sequence[float], defect_types: Sequence[str]) -> dict[str, dict]:
    """One defect type against all normal images (used for geometry-defined defect types in H1)."""
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, float)
    t = np.asarray(defect_types, dtype=object)
    normal = y == 0
    out = {}
    for dt in sorted({x for x, lab in zip(t, y) if lab == 1}):
        sel = normal | ((y == 1) & (t == dt))
        out[str(dt)] = {"n_anomalous": int(((y == 1) & (t == dt)).sum()), "image_auroc": float(roc_auc_score(y[sel], s[sel]))}
    return out
