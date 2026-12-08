"""Tail-curve false-alarm fractions and the binary-search CRC threshold of the H3' analysis (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parents[1] / "scripts").iterdir() if p.is_dir()]
from h3_analysis import crc_lambda, frac_above  # noqa: E402

from fsiad.metrics.calibration import crc_false_alarm_threshold  # noqa: E402

FR = np.geomspace(1e-5, 0.3, 96)


def tail(m):
    s = np.sort(m.ravel())[::-1]
    return s[np.minimum((FR * s.size).astype(int), s.size - 1)]


def test_frac_above_matches_empirical_fraction():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(300, 300))
    t = tail(m)
    for f in (0.001, 0.01, 0.1):
        x = np.quantile(m, 1 - f)
        assert abs(frac_above(t, FR, x) - f) < 0.15 * f
    assert frac_above(t, FR, m.max() + 1) == 0.0


def test_crc_lambda_agrees_with_reference_and_infeasibility():
    rng = np.random.default_rng(1)
    maps = [rng.normal(size=(120, 120)) for _ in range(60)]
    lam, ok = crc_lambda([tail(m) for m in maps], FR, 0.05)
    ref, ok2 = crc_false_alarm_threshold(maps, 0.05)
    assert ok and ok2 and abs(lam - ref) < 0.05
    assert crc_lambda([tail(m) for m in maps[:8]], FR, 0.01) == (float("inf"), False)
