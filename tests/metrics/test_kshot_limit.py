"""Ideal K-shot threshold error and oracle detection (task 5.13) on synthetic scores."""
import numpy as np
import pytest

from fsiad.metrics import kshot_limit as kl
from fsiad.metrics.threshold_rules import support_threshold


def test_true_far_of_the_t_limit_has_mean_alpha_and_matches_the_rule():
    rng = np.random.default_rng(0)
    from scipy import stats as sps
    p = kl.true_far_of_t_limit(4, 0.1, 200000, rng)
    q = np.array([sps.norm.sf(support_threshold("support_t", r, 0.1)) for r in rng.normal(size=(20000, 4))])
    assert abs(p.mean() - 0.1) < 0.002 and abs(np.abs(p - 0.1).mean() - np.abs(q - 0.1).mean()) < 0.003


def test_ideal_study_tends_to_the_finite_test_error_for_many_supports():
    e = kl.ideal_study(20000, 0.1, [30, 100], [1, 1], 5, 4000, np.random.default_rng(1)).mean()
    assert e == pytest.approx((kl.finite_test_error(0.1, 30) + kl.finite_test_error(0.1, 100)) / 2, abs=0.002)


def test_detection_at_far():
    assert kl.detection_at_far([0, 1, 2, 3], [10, 11], 0.0) == 1.0
    assert kl.detection_at_far([0, 1, 2, 3], [2.5, 0.5], 0.25) == 0.5
    x = np.random.default_rng(2).normal(size=4000)
    assert kl.detection_at_far(x, x, 0.3) == pytest.approx(0.3, abs=1e-3)
