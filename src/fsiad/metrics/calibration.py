"""Label-free operating-point calibration (P4 analysis axis; pre-registration Sections 4.1 H3 and 6.3).

* Support-normalized scores: s~ = (s - median_ref) / IQR_ref from leave-one-reference-out scores.
* Split-conformal image threshold: the ceil((n+1)(1-alpha))-th smallest calibration score;
  infeasible (returned as +inf) when that rank exceeds n.
* Conformal risk control for the false-alarm area: the smallest lambda on a grid with
  (n/(n+1)) * mean_i L_i(lambda) + B/(n+1) <= alpha, where L_i(lambda) is the fraction of pixels of
  calibration unit i scoring above lambda (non-increasing in lambda, bounded by B = 1);
  infeasible when B/(n+1) > alpha.
* Realized quantities on held-out normal/anomalous data: FAR, miss rate, false-alarm area, and the
  across-category spread of FAR at one transferred threshold.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ------------------------------------------------------------------ normalization
def robust_normalizer(ref_scores: Sequence[float], min_scale: float = 1e-8) -> tuple[float, float]:
    r = np.asarray(ref_scores, float).ravel()
    if r.size == 0:
        raise ValueError("no reference scores")
    q25, med, q75 = np.percentile(r, [25, 50, 75])
    return float(med), float(max(q75 - q25, min_scale))


def normalize(scores, center: float, scale: float):
    return (np.asarray(scores, float) - center) / scale


# ------------------------------------------------------------------ image level (split conformal)
def split_conformal_threshold(cal_scores: Sequence[float], alpha: float) -> tuple[float, bool]:
    """Threshold t with P(normal score > t) <= alpha under exchangeability; (inf, False) if infeasible."""
    s = np.sort(np.asarray(cal_scores, float).ravel())
    n = s.size
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf"), False
    return float(s[k - 1]), True


# ------------------------------------------------------------------ pixel level (conformal risk control)
def false_alarm_fraction(score_map: np.ndarray, lam: float) -> float:
    return float(np.mean(np.asarray(score_map) > lam))


def crc_false_alarm_threshold(cal_maps: Sequence[np.ndarray], alpha: float, lambdas: np.ndarray | None = None,
                              B: float = 1.0) -> tuple[float, bool]:
    """Conformal-risk-control threshold on the expected false-alarm area per normal unit."""
    n = len(cal_maps)
    if n == 0 or B / (n + 1) > alpha:
        return float("inf"), False
    if lambdas is None:
        allv = np.concatenate([np.asarray(m, float).ravel() for m in cal_maps])
        lambdas = np.unique(np.quantile(allv, np.linspace(0, 1, 2049)))
    lambdas = np.sort(np.asarray(lambdas, float))
    flat = [np.sort(np.asarray(m, float).ravel()) for m in cal_maps]
    for lam in lambdas:  # ascending lambda -> risk non-increasing; take the first feasible (smallest)
        risk = np.mean([1.0 - np.searchsorted(f, lam, side="right") / f.size for f in flat])
        if n / (n + 1) * risk + B / (n + 1) <= alpha:
            return float(lam), True
    return float(lambdas[-1]), True  # risk at the top of the grid is ~0, so the bound holds there


def spatial_blocks(score_map: np.ndarray, grid: tuple[int, int] = (2, 2)) -> list[np.ndarray]:
    """Non-overlapping spatial blocks used as calibration units when K = 1."""
    h, w = score_map.shape[:2]
    ys = np.linspace(0, h, grid[0] + 1).astype(int)
    xs = np.linspace(0, w, grid[1] + 1).astype(int)
    return [score_map[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] for i in range(grid[0]) for j in range(grid[1])]


# ------------------------------------------------------------------ realized quantities
def realized_far(normal_scores: Sequence[float], thr: float) -> float:
    s = np.asarray(normal_scores, float)
    return float(np.mean(s > thr)) if s.size else float("nan")


def miss_rate(anomalous_scores: Sequence[float], thr: float) -> float:
    s = np.asarray(anomalous_scores, float)
    return float(np.mean(s <= thr)) if s.size else float("nan")


def realized_false_alarm_area(normal_maps: Sequence[np.ndarray], thr: float) -> float:
    return float(np.mean([false_alarm_fraction(m, thr) for m in normal_maps])) if len(normal_maps) else float("nan")


def far_spread(far_by_category: dict[str, float]) -> dict[str, float]:
    v = np.asarray([x for x in far_by_category.values() if np.isfinite(x)], float)
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "range": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=0)), "range": float(v.max() - v.min()), "n": int(v.size)}


def transferred_threshold(pooled_normalized_cal: Sequence[float], alpha: float) -> tuple[float, bool]:
    """One normalized threshold for all categories, from calibration scores pooled over development categories."""
    return split_conformal_threshold(pooled_normalized_cal, alpha)
