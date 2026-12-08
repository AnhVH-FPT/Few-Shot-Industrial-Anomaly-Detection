"""Image- and pixel-level anomaly detection metrics (pre-registered definitions, Section 6.3).

Pixel metrics are computed at native ground-truth resolution with ``N_BINS`` uniformly spaced
score thresholds between the per-category minimum and maximum score. All pixel quantities are
derived from one ``PixelStats`` object (non-defect histogram + one histogram per ground-truth
region), which makes P-AUROC, AUPRO and the defect-size stratification of P3 consistent by
construction and keeps memory linear in the number of pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

N_BINS = 4096
STRUCT_8 = np.ones((3, 3), dtype=bool)  # 8-connectivity for ground-truth regions


# ----------------------------------------------------------------------------------- image level
def image_metrics(labels: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    """I-AUROC, I-AP and I-F1max (F1 at the best threshold; reported, but oracle by construction)."""
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    if y.min() == y.max():
        raise ValueError("image metrics need both normal and anomalous samples")
    p, r, _ = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return {"image_auroc": float(roc_auc_score(y, s)), "image_ap": float(average_precision_score(y, s)),
            "image_f1_max": float(np.max(f1))}


# ----------------------------------------------------------------------------------- pixel level
@dataclass
class PixelStats:
    lo: float
    hi: float
    n_bins: int
    neg_hist: np.ndarray                       # (n_bins,) counts of non-defect pixels per score bin
    region_hist: np.ndarray                    # (R, n_bins) counts of each region's pixels per bin
    region_area: np.ndarray                    # (R,) pixels per region
    region_frac: np.ndarray                    # (R,) region area / image area
    region_image: np.ndarray                   # (R,) index of the image containing the region
    image_defect_frac: list[float] = field(default_factory=list)  # total defect area fraction per image

    @property
    def n_neg(self) -> int:
        return int(self.neg_hist.sum())

    @property
    def pos_hist(self) -> np.ndarray:
        return self.region_hist.sum(axis=0) if len(self.region_hist) else np.zeros(self.n_bins, np.int64)


def _to_bins(score_map: np.ndarray, lo: float, hi: float, n_bins: int) -> np.ndarray:
    scale = n_bins / (hi - lo) if hi > lo else 0.0
    idx = np.floor((np.asarray(score_map, dtype=np.float64) - lo) * scale).astype(np.int64)
    return np.clip(idx, 0, n_bins - 1)


def score_range(maps: Iterable[np.ndarray]) -> tuple[float, float]:
    lo, hi = np.inf, -np.inf
    for m in maps:
        lo, hi = min(lo, float(np.min(m))), max(hi, float(np.max(m)))
    if not np.isfinite(lo):
        raise ValueError("empty score maps")
    return lo, (hi if hi > lo else lo + 1e-12)


class PixelStatsAccumulator:
    """Streaming accumulation (one image at a time) for a pre-declared score range."""

    def __init__(self, lo: float, hi: float, n_bins: int = N_BINS):
        self.lo, self.hi, self.n_bins = float(lo), float(hi), int(n_bins)
        self.neg = np.zeros(self.n_bins, np.int64)
        self.reg_hist: list[np.ndarray] = []
        self.reg_area: list[int] = []
        self.reg_frac: list[float] = []
        self.reg_img: list[int] = []
        self.img_frac: list[float] = []
        self._n_img = 0

    def add(self, mask: np.ndarray, score_map: np.ndarray) -> None:
        mask = np.asarray(mask).astype(bool)
        if mask.shape != np.shape(score_map):
            raise ValueError(f"mask shape {mask.shape} != score map shape {np.shape(score_map)}")
        b = _to_bins(score_map, self.lo, self.hi, self.n_bins)
        self.neg += np.bincount(b[~mask], minlength=self.n_bins)
        self.img_frac.append(float(mask.mean()))
        if mask.any():
            lab, n = ndimage.label(mask, structure=STRUCT_8)
            flat = lab.ravel()
            sel = flat > 0
            joint = (flat[sel] - 1) * self.n_bins + b.ravel()[sel]
            h = np.bincount(joint, minlength=n * self.n_bins).reshape(n, self.n_bins)
            area = h.sum(axis=1)
            self.reg_hist.extend(h)
            self.reg_area.extend(area.tolist())
            self.reg_frac.extend((area / mask.size).tolist())
            self.reg_img.extend([self._n_img] * n)
        self._n_img += 1

    def finalize(self) -> PixelStats:
        rh = np.stack(self.reg_hist) if self.reg_hist else np.zeros((0, self.n_bins), np.int64)
        return PixelStats(self.lo, self.hi, self.n_bins, self.neg.copy(), rh, np.asarray(self.reg_area, np.int64),
                          np.asarray(self.reg_frac, np.float64), np.asarray(self.reg_img, np.int64), list(self.img_frac))


class GPUPixelStatsAccumulator(PixelStatsAccumulator):
    """Same statistics as ``PixelStatsAccumulator`` with binning and histogramming on a CUDA device.

    Binning uses the identical float64 arithmetic ((s - lo) * scale, floor, clip), and histograms are integer
    counts, so the resulting PixelStats are bit-identical to the CPU path (checked in tests/metrics). Region
    labelling (8-connectivity) stays on the CPU because it depends only on the ground-truth mask.
    """

    def __init__(self, lo: float, hi: float, n_bins: int = N_BINS, device: str = "cuda"):
        super().__init__(lo, hi, n_bins)
        import torch
        self._torch, self._dev = torch, torch.device(device)
        self._neg_t = torch.zeros(self.n_bins, dtype=torch.int64, device=self._dev)

    def add(self, mask: np.ndarray, score_map: np.ndarray) -> None:
        torch = self._torch
        mask = np.asarray(mask).astype(bool)
        if mask.shape != np.shape(score_map):
            raise ValueError(f"mask shape {mask.shape} != score map shape {np.shape(score_map)}")
        scale = self.n_bins / (self.hi - self.lo) if self.hi > self.lo else 0.0
        s = torch.as_tensor(np.asarray(score_map), device=self._dev).to(torch.float64)
        b = torch.clamp(torch.floor((s - self.lo) * scale).to(torch.int64), 0, self.n_bins - 1).ravel()
        mt = torch.as_tensor(mask, device=self._dev).ravel()
        self._neg_t += torch.bincount(b[~mt], minlength=self.n_bins)
        self.img_frac.append(float(mask.mean()))
        if mask.any():
            lab, n = ndimage.label(mask, structure=STRUCT_8)
            lt = torch.as_tensor(lab.ravel().astype(np.int64), device=self._dev)
            sel = lt > 0
            joint = (lt[sel] - 1) * self.n_bins + b[sel]
            h = torch.bincount(joint, minlength=n * self.n_bins).reshape(n, self.n_bins).cpu().numpy()
            area = h.sum(axis=1)
            self.reg_hist.extend(h)
            self.reg_area.extend(area.tolist())
            self.reg_frac.extend((area / mask.size).tolist())
            self.reg_img.extend([self._n_img] * n)
        self._n_img += 1

    def finalize(self) -> PixelStats:
        self.neg = self._neg_t.cpu().numpy()
        return super().finalize()


def _default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def compute_pixel_stats(masks: Sequence[np.ndarray], maps: Sequence[np.ndarray], n_bins: int = N_BINS,
                        score_lo: float | None = None, score_hi: float | None = None,
                        device: str | None = None) -> PixelStats:
    """Build PixelStats for a category; masks and maps may have different shapes per image.

    ``device``: "cpu" (reference path), "cuda", or None (CUDA when available). Both paths give identical output.
    """
    if len(masks) != len(maps):
        raise ValueError("masks and maps must have the same length")
    if score_lo is None or score_hi is None:
        score_lo, score_hi = score_range(maps)
    device = device or _default_device()
    acc = (PixelStatsAccumulator(score_lo, score_hi, n_bins) if device == "cpu"
           else GPUPixelStatsAccumulator(score_lo, score_hi, n_bins, device))
    for m, s in zip(masks, maps):
        acc.add(m, s)
    return acc.finalize()


def pixel_auroc_from_stats(st: PixelStats, region_sel: np.ndarray | None = None) -> float:
    """P-AUROC with binned scores (ties within a bin count one half). Positives: selected regions' pixels."""
    pos = st.region_hist[region_sel].sum(axis=0) if region_sel is not None else st.pos_hist
    n_pos, n_neg = pos.sum(), st.neg_hist.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # P(score_pos > score_neg) + 0.5 P(equal bin)
    neg_below = np.concatenate([[0], np.cumsum(st.neg_hist)[:-1]])
    num = np.sum(pos * (neg_below + 0.5 * st.neg_hist))
    return float(num / (n_pos * n_neg))


def pro_curve(st: PixelStats, region_sel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """FPR and mean per-region overlap at every threshold (descending), starting at (0, 0)."""
    rh = st.region_hist[region_sel] if region_sel is not None else st.region_hist
    if len(rh) == 0:
        raise ValueError("PRO requires at least one ground-truth region")
    area = rh.sum(axis=1, keepdims=True).astype(np.float64)
    cov = np.cumsum(rh[:, ::-1], axis=1) / area            # coverage at thresholds from top bin downward
    pro = cov.mean(axis=0)
    fpr = np.cumsum(st.neg_hist[::-1]) / max(st.neg_hist.sum(), 1)
    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], pro])


def aupro_from_stats(st: PixelStats, fpr_limit: float = 0.3, region_sel: np.ndarray | None = None) -> float:
    fpr, pro = pro_curve(st, region_sel)
    return integrate_to_limit(fpr, pro, fpr_limit) / fpr_limit


def integrate_to_limit(x: np.ndarray, y: np.ndarray, limit: float) -> float:
    """Trapezoidal integral of y(x) on [0, limit], with linear interpolation at the limit."""
    keep = x <= limit
    xs, ys = list(x[keep]), list(y[keep])
    j = int(np.argmax(x > limit)) if np.any(x > limit) else None
    if j is not None and j > 0 and xs[-1] < limit:
        x0, x1, y0, y1 = x[j - 1], x[j], y[j - 1], y[j]
        xs.append(limit)
        ys.append(y0 + (y1 - y0) * (limit - x0) / max(x1 - x0, 1e-15))
    return float(np.trapezoid(ys, xs))


def pixel_auroc(masks, maps, n_bins: int = N_BINS) -> float:
    return pixel_auroc_from_stats(compute_pixel_stats(masks, maps, n_bins))


def aupro(masks, maps, fpr_limit: float = 0.3, n_bins: int = N_BINS) -> float:
    return aupro_from_stats(compute_pixel_stats(masks, maps, n_bins), fpr_limit)
