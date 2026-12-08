"""Phase 2 components: synthetic generator, feature cache keys, baseline helpers, and the test-set lock boundary.

No test image is read here; the synthetic and cache tests use val_normal / support images only.
"""
from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from fsiad.baselines.base import mean_top1p, nn_min_cosine_distance, nn_min_l2_distance
from fsiad.data.splits import load_split
from fsiad.features.cache import LAYER_SETS, FeatureCache
from fsiad.synthetic.generator import GEOMETRIC, TYPES, array_sha256, generator_seed, proxy_plan, synthesize
from fsiad.synthetic.proxy import load_rgb
from fsiad.utils.paths import PROJECT_ROOT


@pytest.fixture(scope="module")
def val_image():
    path = load_split("mvtec_ad", 1, 42)["categories"]["screw"]["val_normal"][0]
    return load_rgb(path)


@pytest.mark.parametrize("kind", TYPES)
def test_generator_is_deterministic_and_labels_changes(val_image, kind):
    gs = generator_seed("mvtec_ad", "screw", 42, 0, kind)
    a, ma, pa = synthesize(val_image, kind, gs)
    b, mb, _ = synthesize(val_image, kind, gs)
    assert array_sha256(a) == array_sha256(b) and array_sha256(ma) == array_sha256(mb)
    assert ma.any() and ma.shape == val_image.shape[:2]
    assert not np.array_equal(a, val_image)
    unchanged = (a == val_image).all(axis=2)
    assert unchanged[ma == 0].mean() > 0.97          # edits stay (almost) inside the ground-truth mask
    if kind == "blob":
        assert pa["mask_area_frac"] < 0.05


def test_generator_seeds_differ_across_units():
    seeds = {generator_seed("visa", c, s, i, t) for c in ("pcb1", "candle") for s in (42, 123) for i in range(3) for t in TYPES}
    assert len(seeds) == 2 * 2 * 3 * len(TYPES)


def test_proxy_plan_is_balanced():
    plan = proxy_plan(16)
    geo = [t for _, t in plan if t in GEOMETRIC]
    assert len(plan) == 32 and len(geo) == 16
    assert {t for _, t in plan} == set(TYPES)


def test_feature_cache_roundtrip(tmp_path):
    img = load_split("visa", 1, 42)["categories"]["pcb1"]["support"][0]
    cache = FeatureCache("vits14", 448, root=tmp_path)
    t = torch.randn(32, 48, 384)
    cache.put(img, "L12", t)
    assert cache.has(img, "L12") and not cache.has(img, "L9-12")
    back = cache.get(img, "L12")
    assert back.dtype == torch.float16 and torch.allclose(back.float(), t.half().float())
    assert set(LAYER_SETS["vitb14"]) == {"L12", "L9-12", "L6-12"}


def test_mean_top1p_matches_official_definition():
    v = np.arange(1000, dtype=float)
    assert mean_top1p(v) == pytest.approx(np.mean(np.arange(990, 1000)))
    assert mean_top1p(np.array([0.1, 0.7, 0.3])) == pytest.approx(0.7)


def test_nearest_neighbour_distances_match_brute_force():
    g = torch.Generator().manual_seed(0)
    q, m = torch.randn(300, 16, generator=g), torch.randn(500, 16, generator=g)
    qn, mn = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(m, dim=1)
    ref_cos = 1 - (qn @ mn.T).max(1).values
    assert torch.allclose(nn_min_cosine_distance(qn, mn, chunk=64), ref_cos, atol=1e-6)
    ref_l2 = torch.cdist(q, m).min(1).values
    assert torch.allclose(nn_min_l2_distance(q, m, chunk=64), ref_l2, atol=1e-4)


def test_only_the_evaluation_package_opens_the_locked_test_set():
    """CLAUDE.md §3.1: LockedTestSet(..., i_am_final_evaluation=True) may appear only in fsiad.evaluation."""
    offenders = []
    for p in list((PROJECT_ROOT / "src").rglob("*.py")) + list((PROJECT_ROOT / "scripts").rglob("*.py")):
        if re.search(r"i_am_final_evaluation\s*=\s*True", p.read_text(encoding="utf-8")):
            if "src/fsiad/evaluation/" not in p.as_posix() and not p.as_posix().endswith("src/fsiad/data/datasets.py"):
                offenders.append(p.relative_to(PROJECT_ROOT).as_posix())
    assert offenders == []
    for pkg in ("synthetic", "features", "baselines"):
        for p in (PROJECT_ROOT / "src" / "fsiad" / pkg).rglob("*.py"):
            assert "LockedTestSet" not in p.read_text(encoding="utf-8"), p


def test_foreground_grid_roundtrip_and_reliability_rule():
    """Proxy v1.1 (P2-4): the stored patch-grid foreground decodes exactly; degenerate masks fall back to the full image."""
    from fsiad.synthetic.foreground import decode_grid, encode_grid, grid_to_pixels
    g = np.zeros((32, 45), bool)
    g[8:20, 10:30] = True
    assert np.array_equal(decode_grid(encode_grid(g)), g)
    m, ok = grid_to_pixels(g, (700, 1000))
    assert ok and m.shape == (700, 1000) and 0.05 < m.mean() < 0.95
    full, ok2 = grid_to_pixels(np.ones((32, 32), bool), (448, 448))
    assert not ok2 and full.all()


def test_synthesize_uses_the_supplied_foreground(val_image):
    """With a supplied foreground, geometric anomalies are centred inside it (v1.1 behaviour)."""
    h, w = val_image.shape[:2]
    fg = np.zeros((h, w), bool)
    fg[h // 3:2 * h // 3, w // 3:2 * w // 3] = True
    for i in range(4):
        gs = generator_seed("mvtec_ad", "screw", 42, i, "rotation")
        _, mask, _ = synthesize(val_image, "rotation", gs, fg=(fg, True))
        ys, xs = np.nonzero(mask)
        assert fg[int(ys.mean()), int(xs.mean())]
