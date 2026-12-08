"""H6: mean level of the false-alarm rate at transferred thresholds (plan v6, Section 12). Pure functions, no file access.

Shapes: a FAR array has one row per (K, seed) pair and one column per target category. The *level error* of a row is
|mean over categories - alpha|. Criterion A compares the larger level error of the two sources between raw and
support-normalized scores. Criterion B requires the normalized FAR, averaged over all rows, to lie in [alpha/2, 2 alpha].
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .calibration import split_conformal_threshold
from .stats import test_family

ALPHAS = (0.05, 0.10, 0.20)
FACTOR = 2.0
N_BOOT, BOOT_SEED = 10_000, 2026
SCORES = ("raw", "norm")


def normalize_image(x: Sequence[float], normalizer: Sequence[float]) -> np.ndarray:
    return (np.asarray(x, float) - normalizer[0]) / normalizer[1]


def source_thresholds(units: Mapping[str, tuple[Sequence[float], Sequence[float]]], alpha: float) -> dict[str, float]:
    """``units``: category -> (raw val_normal image scores, (median, IQR)). One pooled split-conformal threshold per score."""
    pools = {"raw": np.concatenate([np.asarray(s, float) for s, _ in units.values()]),
             "norm": np.concatenate([normalize_image(s, n) for s, n in units.values()])}
    out = {}
    for name, pool in pools.items():
        out[name], feasible = split_conformal_threshold(pool, alpha)
        if not feasible:
            raise ValueError(f"threshold infeasible at alpha = {alpha}")
    return out


def level_error(far: np.ndarray, alpha: float) -> np.ndarray:
    return np.abs(np.asarray(far, float).mean(axis=1) - alpha)


def category_bootstrap(far: np.ndarray) -> list[float]:
    """95% percentile interval of the mean FAR when the target categories are resampled."""
    per_cat = np.asarray(far, float).mean(axis=0)
    rng = np.random.default_rng(BOOT_SEED)
    m = per_cat[rng.integers(0, per_cat.size, size=(N_BOOT, per_cat.size))].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def h6_verdict(far: Mapping[str, Mapping[float, Mapping[str, np.ndarray]]]) -> dict:
    """``far[source][alpha]["raw" | "norm"]`` -> array (pairs, categories)."""
    for src in far:
        for a in ALPHAS:
            for s in SCORES:
                if not np.isfinite(far[src][a][s]).all():
                    raise ValueError(f"missing FAR values: {src}, alpha {a}, {s}")
    worst = {a: {s: np.max([level_error(far[src][a][s], a) for src in far], axis=0) for s in SCORES} for a in ALPHAS}
    fam = test_family({f"a{a}": (worst[a]["raw"], worst[a]["norm"]) for a in ALPHAS})   # positive difference: norm is better
    for a in ALPHAS:
        t = fam["tests"][f"a{a}"]
        t.update({"mean_worst_error_raw": float(worst[a]["raw"].mean()), "mean_worst_error_norm": float(worst[a]["norm"].mean()),
                  "normalized_better": bool(t["reject_h0"] and t["median_diff"] > 0)})
    level = {}
    for src in far:
        for a in ALPHAS:
            rec = {}
            for s in SCORES:
                m = float(np.mean(far[src][a][s]))
                rec[s] = {"mean_far": m, "ci95_over_categories": category_bootstrap(far[src][a][s]),
                          "mean_level_error": float(level_error(far[src][a][s], a).mean()),
                          "within_factor_2": bool(a / FACTOR <= m <= a * FACTOR)}
            level[f"{src}|a{a}"] = rec
    A = all(t["normalized_better"] for t in fam["tests"].values())
    B = all(v["norm"]["within_factor_2"] for v in level.values())
    return {"criterion_A_worst_case_family": fam, "criterion_A": bool(A), "criterion_B_levels": level, "criterion_B": bool(B),
            "supported": bool(A and B)}
