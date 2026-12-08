"""Error of an alarm threshold that must be expected for ideal scores, and detection at a given false-alarm rate (task 5.13). Pure functions."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats as sps


def true_far_of_t_limit(k: int, alpha: float, size: int | tuple, rng: np.random.Generator) -> np.ndarray:
    """True FAR of the t prediction limit from k independent normal scores, for ``size`` random support sets. Its mean is alpha."""
    mean = rng.normal(size=size) / np.sqrt(k)
    sd = np.sqrt(rng.chisquare(k - 1, size) / (k - 1))
    return sps.norm.sf(mean + sps.t.ppf(1 - alpha, k - 1) * sd * np.sqrt(1 + 1 / k))


def ideal_study(k: int, alpha: float, n_normal: Sequence[int], weights: Sequence[float], n_seeds: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Weighted mean category error |FAR - alpha| of ``reps`` simulated studies with ideal normal scores.

    Each category keeps its test images over the seeds, as in the real study; the support sets of the seeds are independent.
    """
    w = np.asarray(weights, float) / np.sum(weights)
    out = np.zeros(reps)
    for n, wi in zip(n_normal, w):
        u = np.sort(rng.uniform(size=(reps, n)), axis=1)                              # tail probabilities of the test images
        p = true_far_of_t_limit(k, alpha, (reps, n_seeds), rng)
        far = (u[:, None, :] < p[:, :, None]).mean(2)
        out += wi * np.abs(far - alpha).mean(1)
    return out


def finite_test_error(alpha: float, n: int) -> float:
    """Expected |FAR - alpha| of the exactly right threshold when FAR is measured on n images."""
    x = np.arange(n + 1)
    return float(np.sum(sps.binom.pmf(x, n, alpha) * np.abs(x / n - alpha)))


def detection_at_far(normal: Sequence[float], anomalous: Sequence[float], far: float) -> float:
    """Linear interpolation of the ROC curve at false-alarm rate ``far`` (ORACLE: needs the labels of the test images)."""
    s0, s1 = np.sort(np.asarray(normal, float)), np.sort(np.asarray(anomalous, float))
    t = np.unique(np.concatenate([s0, s1]))
    f = np.concatenate([[1.0], 1 - np.searchsorted(s0, t, side="right") / s0.size])
    d = np.concatenate([[1.0], 1 - np.searchsorted(s1, t, side="right") / s1.size])
    f, d = f[::-1], d[::-1]
    keep = np.concatenate([np.diff(f) > 0, [True]])                                   # highest detection at equal FAR
    f, d = f[keep], d[keep]
    return float(np.interp(far, f, d))
