"""Pre-registered statistical protocol (Section 4.2): paired two-sided Wilcoxon signed-rank tests
(zero_method="pratt") over (category, seed) pairs, Holm-Bonferroni correction within a hypothesis
family, median paired difference with a percentile bootstrap CI, and matched-pairs rank-biserial r."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy import stats as sps

BOOT_SEED = 2026
N_BOOT = 10_000


def rank_biserial(diff: Sequence[float]) -> float:
    d = np.asarray(diff, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(d))
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def bootstrap_median_ci(diff: Sequence[float], n_boot: int = N_BOOT, seed: int = BOOT_SEED, ci: float = 0.95) -> tuple[float, float]:
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    meds = np.median(d[rng.integers(0, d.size, size=(n_boot, d.size))], axis=1)
    a = (1 - ci) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def wilcoxon_paired(treatment: Sequence[float], control: Sequence[float], zero_method: str = "pratt") -> dict:
    """Two-sided paired test of treatment vs control (positive median_diff = treatment better)."""
    t, c = np.asarray(treatment, float), np.asarray(control, float)
    if t.shape != c.shape or t.ndim != 1:
        raise ValueError("paired 1-D arrays of equal length required")
    d = t - c
    if np.all(d == 0):
        stat, p = 0.0, 1.0
    else:
        res = sps.wilcoxon(t, c, zero_method=zero_method, alternative="two-sided")
        stat, p = float(res.statistic), float(res.pvalue)
    lo, hi = bootstrap_median_ci(d)
    return {"n": int(d.size), "statistic": stat, "p_value": p, "median_diff": float(np.median(d)),
            "mean_diff": float(np.mean(d)), "ci95_median_diff": [lo, hi], "rank_biserial": rank_biserial(d)}


def holm_bonferroni(pvals: Sequence[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm step-down adjusted p-values (monotone, capped at 1) and rejection flags."""
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist(), (adj <= alpha).tolist()


def test_family(comparisons: Mapping[str, tuple[Sequence[float], Sequence[float]]], alpha: float = 0.05) -> dict:
    """Run Wilcoxon tests for a hypothesis family and apply Holm-Bonferroni across it."""
    names = list(comparisons)
    res = {n: wilcoxon_paired(*comparisons[n]) for n in names}
    adj, rej = holm_bonferroni([res[n]["p_value"] for n in names], alpha)
    for n, a, r in zip(names, adj, rej):
        res[n]["p_holm"] = a
        res[n]["reject_h0"] = bool(r)
    return {"alpha": alpha, "correction": "holm-bonferroni", "tests": res}


test_family.__test__ = False  # not a pytest test despite the name


def mean_std_over_seeds(values_by_seed: Mapping[int, float]) -> dict:
    v = np.asarray(list(values_by_seed.values()), float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n_seeds": int(v.size)}
