"""Alarm-threshold rules that need no anomalous image (task 5.12). Pure functions, no file access.

Inputs: ``ref`` = leave-one-support-out scores of the target category; source pool = (ref, val_normal scores) of every source
category. Each rule returns a threshold on the RAW score of the target category; an image raises an alarm if its score is higher.

Rules that use only the K supports of the target product
  support_max     largest reference score (has no target level)
  support_gauss   mean + z * sd: normal quantile
  support_t       mean + t * sd * sqrt(1 + 1/K): normal prediction limit with K - 1 degrees of freedom
Rules that transfer one split-conformal quantile of pooled source val_normal scores
  raw             no normalization
  center          score - median(ref)
  ratio           score / median(ref)
  mean_sd         (score - mean) / sd
  median_mad      (score - median) / MAD, the normalizer of arXiv 2610.00236
  median_iqr      (score - median) / IQR, the normalizer of H3' and H6
All constants were fixed before the first score of the study was computed.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy import stats as sps

from .calibration import split_conformal_threshold

SUPPORT_RULES = ("support_max", "support_gauss", "support_t")
TRANSFER_RULES = ("raw", "center", "ratio", "mean_sd", "median_mad", "median_iqr")
EPS = 1e-8


def location_scale(rule: str, ref: Sequence[float]) -> tuple[float, float]:
    r = np.asarray(ref, float)
    med = float(np.median(r))
    if rule == "raw":
        return 0.0, 1.0
    if rule == "center":
        return med, 1.0
    if rule == "ratio":
        return 0.0, max(med, EPS)
    if rule == "mean_sd":
        return float(r.mean()), max(float(r.std(ddof=1)), EPS)
    if rule == "median_mad":
        return med, max(float(np.median(np.abs(r - med))), EPS)
    if rule == "median_iqr":
        q25, q75 = np.percentile(r, [25, 75])
        return med, max(float(q75 - q25), EPS)
    raise ValueError(rule)


def support_threshold(rule: str, ref: Sequence[float], alpha: float) -> float:
    r = np.asarray(ref, float)
    if rule == "support_max":
        return float(r.max())
    sd = float(r.std(ddof=1))
    if rule == "support_gauss":
        return float(r.mean() + sps.norm.ppf(1 - alpha) * sd)
    if rule == "support_t":
        return float(r.mean() + sps.t.ppf(1 - alpha, r.size - 1) * sd * np.sqrt(1 + 1 / r.size))
    raise ValueError(rule)


def pooled_quantile(rule: str, source: Mapping[str, tuple[Sequence[float], Sequence[float]]], alpha: float) -> float:
    pool = []
    for ref, val in source.values():
        loc, sc = location_scale(rule, ref)
        pool.append((np.asarray(val, float) - loc) / sc)
    t, feasible = split_conformal_threshold(np.concatenate(pool), alpha)
    if not feasible:
        raise ValueError(f"threshold infeasible at alpha = {alpha}")
    return t


def transferred_threshold(rule: str, q: float, ref: Sequence[float]) -> float:
    loc, sc = location_scale(rule, ref)
    return loc + sc * q
