"""Threshold rules of the threshold study on synthetic scores."""
import numpy as np
import pytest

from fsiad.metrics import threshold_rules as tr
from fsiad.metrics.calibration import robust_normalizer


def test_median_iqr_equals_the_h6_normalizer():
    r = np.random.default_rng(0).gamma(2.0, size=8)
    assert tr.location_scale("median_iqr", r) == pytest.approx(robust_normalizer(r))


def test_support_t_has_the_nominal_level_for_gaussian_scores_and_gauss_does_not():
    rng, a, n = np.random.default_rng(1), 0.1, 20000
    far = {r: np.mean([rng.normal() > tr.support_threshold(r, rng.normal(size=4), a) for _ in range(n)]) for r in ("support_t", "support_gauss")}
    assert abs(far["support_t"] - a) < 0.01 and far["support_gauss"] > a + 0.03


@pytest.mark.parametrize("rule", ["mean_sd", "median_mad", "median_iqr"])
def test_normalized_transfer_is_invariant_to_location_and_scale_of_the_target(rule):
    rng = np.random.default_rng(2)
    src = {c: (rng.normal(size=8), rng.normal(size=16)) for c in "abcdefgh"}
    q, ref = tr.pooled_quantile(rule, src, 0.1), rng.normal(size=8)
    t = tr.transferred_threshold(rule, q, ref)
    assert tr.transferred_threshold(rule, q, 5.0 + 3.0 * ref) == pytest.approx(5.0 + 3.0 * t)
    assert tr.transferred_threshold("raw", 1.5, ref) == 1.5


def test_identical_references_do_not_divide_by_zero():
    for rule in tr.TRANSFER_RULES:
        assert np.isfinite(tr.location_scale(rule, [0.3, 0.3])).all()
