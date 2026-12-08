"""Unit tests of the Phase 4 follow-up analyses (tasks 5.9 to 5.11) on synthetic arrays only."""
import sys

import numpy as np
import torch

from fsiad.baselines.anomalydino import background_mask, background_mask_gpu, first_component_gpu
from fsiad.evaluation.shift_crop import views, window, window_is_border_free
from fsiad.models.foveated import tile_grid
from fsiad.utils.paths import PROJECT_ROOT

sys.path[:0] = [str(p) for p in (PROJECT_ROOT / "scripts").iterdir() if p.is_dir()]


def _tokens(seed: int, grid=(32, 40), dim=64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:grid[0], :grid[1]]
    fg = ((yy - 16) ** 2 + (xx - 20) ** 2 < 140).ravel()
    v = rng.normal(size=dim)
    return (rng.normal(size=(fg.size, dim)) + np.outer(np.where(fg, 30.0, -15.0), v / np.linalg.norm(v))).astype(np.float32), grid


def test_gpu_masking_equals_the_cpu_version():
    for seed in range(5):
        t, grid = _tokens(seed)
        assert np.array_equal(background_mask(t, grid), background_mask_gpu(torch.from_numpy(t), grid))


def test_first_component_matches_sklearn_with_a_small_eigenvalue_gap():
    from sklearn.decomposition import PCA

    x = np.random.default_rng(3).normal(size=(500, 48)).astype(np.float32)       # no dominant direction: eigensolver fallback
    ref = PCA(n_components=1, svd_solver="full").fit_transform(x)
    assert np.abs(first_component_gpu(torch.from_numpy(x)) - ref).max() < 1e-3


def test_shift_window_has_no_filled_pixels():
    for shape in ((1024, 1024), (700, 700), (1000, 1500), (1284, 1168)):
        assert window_is_border_free(shape)
    img = np.random.default_rng(0).integers(1, 255, (300, 400, 3), np.uint8)
    mask = np.zeros((300, 400), np.uint8)
    mask[140:160, 190:210] = 1
    v = views(img, mask)
    assert v["clean"][0].shape == v["shifted"][0].shape and v["clean"][1].any() and v["shifted"][1].any()
    assert np.array_equal(v["clean"][0], img[window((300, 400))])


def test_level_matching_removes_a_constant_tile_offset():
    import tile_brightness as tb

    cn = np.random.default_rng(1).normal(size=(32, 32)).astype(np.float32)
    origins, up = tile_grid(64, 64), tb.upsample2(cn)
    fn = np.stack([up[y:y + 16, x:x + 16] + 3.0 for y, x in origins])            # fine = coarse + constant
    fv = np.ones(fn.shape, bool)
    m = tb.four_maps(cn, fn, fv, origins, [5, 6])
    assert np.allclose(m["matched"], up, atol=1e-5)
    region = np.zeros((64, 64), bool)
    region[16:32, 16:48] = True
    assert np.allclose(m["max"][region], up[region] + 3.0, atol=1e-5) and np.allclose(m["max"][~region], up[~region])
    assert abs(tb.seam_step(m["max"], region, np.ones_like(region)) - tb.seam_step(up, region, np.ones_like(region)) - 3.0) < 1e-4
