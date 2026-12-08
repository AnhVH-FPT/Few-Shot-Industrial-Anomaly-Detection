"""Synthetic proxy v2.0 (plan amendment v3): determinism, composition, finer geometric magnitudes."""
import numpy as np

from fsiad.synthetic import generator_v2 as g2


def _img():
    rng = np.random.default_rng(0)
    img = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    fg = np.zeros((256, 256), bool)
    fg[40:216, 40:216] = True
    return img, (fg, True)


def test_plan_composition():
    plan = g2.proxy_plan(16)
    geo = [k for _, k in plan if k in g2.GEOMETRIC]
    non = [k for _, k in plan if k in g2.NON_GEOMETRIC]
    assert len(geo) == 16 and len(non) == 16 and set(geo) == set(g2.GEOMETRIC)


def test_deterministic_and_seed_depends_on_scale():
    img, fg = _img()
    for kind in g2.TYPES:
        s = g2.generator_seed("d", "c", 42, 0, kind, 1.0)
        a, ma, _ = g2.synthesize(img, kind, s, fg)
        b, mb, _ = g2.synthesize(img, kind, s, fg)
        assert np.array_equal(a, b) and np.array_equal(ma, mb) and ma.any()
    assert g2.generator_seed("d", "c", 42, 0, "rotation", 1.0) != g2.generator_seed("d", "c", 42, 0, "rotation", 0.6667)


def test_geometric_magnitudes_within_declared_ranges():
    img, fg = _img()
    for i in range(10):
        _, _, p = g2.synthesize(img, "rotation", g2.generator_seed("d", "c", 1, i, "rotation", 1.0), fg)
        assert 5 <= abs(p["angle_deg"]) <= 25
        _, _, p = g2.synthesize(img, "displacement", g2.generator_seed("d", "c", 1, i, "displacement", 1.0), fg)
        assert p["shift_px"] <= 0.20 * p["side"] + 1e-6
        _, _, p = g2.synthesize(img, "part_pose", g2.generator_seed("d", "c", 1, i, "part_pose", 1.0), fg)
        assert 3 <= abs(p["angle_deg"]) <= 15 and p["shift_px"] <= 0.08 * p["box_side"] + 1e-6
