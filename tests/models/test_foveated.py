"""Foveated inference (plan v5, Section 11.4): tiling, tile selection and fusion on synthetic arrays only."""
import numpy as np

from fsiad.models import foveated as fv


def test_square_image_gives_16_tiles_without_overlap():
    origins = fv.tile_grid(64, 64)
    assert len(origins) == 16
    assert origins[0] == (0, 0) and origins[-1] == (48, 48)


def test_edge_tiles_shift_inward():
    assert fv.tile_origins(70) == [0, 16, 32, 48, 54]
    assert fv.tile_origins(10) == [0]
    for y, x in fv.tile_grid(70, 90):
        assert y + fv.TILE_TOK <= 70 and x + fv.TILE_TOK <= 90


def test_fine_view_is_twice_the_coarse_view():
    img = np.zeros((900, 1350, 3), np.uint8)
    t = fv.fine_view(img, (448, 672))
    assert tuple(t.shape) == (3, 896, 1344)


def test_tile_selection_by_max_and_ties_to_lower_index():
    up = np.zeros((64, 64), np.float32)
    up[50, 50] = 5.0          # tile 15
    up[3, 20] = 4.0           # tile 1
    origins = fv.tile_grid(64, 64)
    assert fv.select_tiles(up, origins, 2) == [15, 1]
    flat = np.zeros((64, 64), np.float32)
    assert fv.select_tiles(flat, origins, 3) == [0, 1, 2]
    assert fv.select_tiles(up, origins, 0) == []


def test_fusion_is_max_inside_selected_tiles_only():
    coarse = np.zeros((32, 32), np.float32)
    origins = fv.tile_grid(64, 64)
    fine = np.full((16, 16, 16), 2.0, np.float32)
    fine[3] = -1.0
    valid = np.ones_like(fine, bool)
    out = fv.fuse(coarse, fine, valid, origins, [0, 3])
    assert out.shape == (64, 64)
    assert np.all(out[:16, :16] == 2.0)            # refined, fine > coarse
    assert np.all(out[:16, 48:] == 0.0)            # refined, coarse > fine
    assert np.all(out[16:, :] == 0.0)              # not refined
    valid[0, :8] = False
    out2 = fv.fuse(coarse, fine, valid, origins, [0])
    assert np.all(out2[:8, :16] == 0.0) and np.all(out2[8:16, :16] == 2.0)


def test_upsampling_preserves_constant_and_order():
    g = np.full((4, 6), 3.0, np.float32)
    assert np.allclose(fv.upsample2(g), 3.0)
    assert fv.upsample2(g).shape == (8, 12)


def test_robust_normalizer():
    mu, tau = fv.robust(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    assert mu == 2.0 and tau == 2.0
