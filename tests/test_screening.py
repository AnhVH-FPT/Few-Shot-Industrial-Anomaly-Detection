"""Screening metrics agree with the exact metric suite on synthetic maps (no dataset images)."""
import numpy as np
import torch

from fsiad.metrics.core import aupro, image_metrics
from fsiad.metrics.evaluate import patch_map_to_pixels
from fsiad.metrics.screening import auroc_batch, prepare_targets, screen_aupro

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_auroc_batch_matches_exact_with_ties():
    rng = np.random.default_rng(0)
    y = np.array([0] * 20 + [1] * 15)
    s = np.round(rng.normal(size=(5, 35)) + y, 1)          # rounding creates ties
    got = auroc_batch(torch.tensor(s, device=DEV), y)
    ref = [image_metrics(y, s[c])["image_auroc"] for c in range(5)]
    assert np.allclose(got, ref, atol=1e-9)


def test_screen_aupro_close_to_exact():
    rng = np.random.default_rng(1)
    H, W, h, w, N = 256, 256, 32, 32, 12
    masks, grids = [], []
    for i in range(N):
        m = np.zeros((H, W), np.uint8)
        g = rng.normal(0, 1, (h, w)).astype(np.float32)
        if i >= 6:
            y, x = rng.integers(20, 200, 2)
            m[y:y + 40, x:x + 30] = 1
            g[y // 8:(y + 40) // 8, x // 8:(x + 30) // 8] += rng.uniform(0.5, 3)
        masks.append(m)
        grids.append(g)
    exact = aupro(masks, [patch_map_to_pixels(g, (H, W)) for g in grids])
    tg = prepare_targets(masks, short_side=128, device=DEV)
    scr = screen_aupro(torch.tensor(np.stack(grids)[None], device=DEV), tg)[0]
    assert abs(scr - exact) < 0.03
