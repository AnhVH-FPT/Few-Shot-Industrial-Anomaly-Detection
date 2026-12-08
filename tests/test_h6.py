"""H6 decision rule (plan v6, Section 12.4) on synthetic FAR tables and scores only."""
from __future__ import annotations

import numpy as np
import pytest

from fsiad.metrics.calibration import split_conformal_threshold
from fsiad.metrics.h6 import ALPHAS, category_bootstrap, h6_verdict, level_error, source_thresholds


def table(raw_factor: dict, norm_factor: dict) -> dict:
    rng = np.random.default_rng(0)
    jitter = lambda a, f: np.clip(a * f + rng.normal(0, 0.02 * a, (20, 8)), 0, 1)  # noqa: E731
    return {s: {a: {"raw": jitter(a, raw_factor[s]), "norm": jitter(a, norm_factor[s])} for a in ALPHAS} for s in ("A", "B")}


def test_supported_only_when_both_criteria_hold():
    good = h6_verdict(table({"A": 1.0, "B": 4.0}, {"A": 1.2, "B": 1.3}))
    assert good["criterion_A"] and good["criterion_B"] and good["supported"]          # raw wins for source A: allowed
    too_loose = h6_verdict(table({"A": 1.0, "B": 4.0}, {"A": 1.2, "B": 2.5}))
    assert too_loose["criterion_A"] and not too_loose["criterion_B"] and not too_loose["supported"]
    raw_better = h6_verdict(table({"A": 1.0, "B": 1.05}, {"A": 1.5, "B": 1.6}))
    assert not raw_better["criterion_A"] and raw_better["criterion_B"] and not raw_better["supported"]
    assert raw_better["criterion_A_worst_case_family"]["tests"]["a0.1"]["reject_h0"]    # significant, but in the wrong direction


def test_too_strict_threshold_fails_criterion_b():
    v = h6_verdict(table({"A": 4.0, "B": 4.0}, {"A": 0.4, "B": 1.0}))
    assert v["criterion_A"] and not v["criterion_B"]


def test_level_error_uses_the_category_mean():
    far = np.array([[0.0, 0.2], [0.1, 0.1]])
    assert np.allclose(level_error(far, 0.1), 0.0)
    lo, hi = category_bootstrap(far)
    assert lo <= 0.1 <= hi


def test_thresholds_match_the_h3_rule():
    rng = np.random.default_rng(1)
    units = {c: (rng.gamma(2, s, 64), (s * 1.5, s)) for c, s in (("x", 0.1), ("y", 0.3), ("z", 1.0))}
    t = source_thresholds(units, 0.1)
    assert t["raw"] == split_conformal_threshold(np.concatenate([u[0] for u in units.values()]), 0.1)[0]
    assert t["norm"] == split_conformal_threshold(np.concatenate([(u[0] - u[1][0]) / u[1][1] for u in units.values()]), 0.1)[0]
    with pytest.raises(ValueError):
        source_thresholds({"x": (np.ones(5), (0.0, 1.0))}, 0.05)


def test_missing_values_are_refused():
    f = table({"A": 1.0, "B": 4.0}, {"A": 1.0, "B": 1.0})
    f["A"][0.1]["raw"][0, 0] = np.nan
    with pytest.raises(ValueError):
        h6_verdict(f)
