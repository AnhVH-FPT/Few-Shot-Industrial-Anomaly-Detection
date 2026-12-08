"""Unit tests of the Phase 3 modules on synthetic token grids (no dataset images)."""
import numpy as np
import torch
import torch.nn.functional as F

from fsiad.models import geometry as geo
from fsiad.models import pose_canonicalizer as pc
from fsiad.models.foreground import fit_foreground, foreground_mask
from fsiad.models.instance_matcher import assign, instances
from fsiad.models.position_aware_scorer import Memory, score_tokens, top_q_mean
from fsiad.models.region_calibrator import local_scale


def _world(n=40, c=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, n, c, generator=g), dim=-1)


def _sample(world, T_test_to_world, h, w):
    """Nearest-neighbour sampling of a world grid at T(test grid)."""
    xy = geo.apply(T_test_to_world, pc.grid_xy(h, w))
    ix = np.clip(np.round(xy).astype(int), 0, world.shape[0] - 1)
    return world[ix[:, 1], ix[:, 0]].reshape(h, w, -1)


def test_umeyama_and_ransac_recover_similarity():
    rng = np.random.default_rng(1)
    T = geo.similarity_matrix(1.1, np.deg2rad(33), 4.0, -2.0)
    src = rng.uniform(0, 30, (200, 2))
    dst = geo.apply(T, src)
    assert np.allclose(geo.umeyama(src, dst), T, atol=1e-8)
    dst_noisy = dst.copy()
    dst_noisy[:80] = rng.uniform(0, 30, (80, 2))           # 40% outliers
    r = geo.ransac_similarity(src, dst_noisy, rng=rng)
    assert r.T is not None and np.allclose(r.T, T, atol=1e-2) and r.n_inliers >= 120
    r2 = geo.ransac_similarity(src, geo.apply(geo.similarity_matrix(2.0, 0, 0, 0), src))
    assert r2.T is None                                      # scale outside [0.8, 1.25] is rejected


def test_canonicalize_recovers_rotation_and_shift():
    world = _world()
    h = w = 20
    anchor = world[5:25, 5:25]
    T_anchor_to_world = geo.similarity_matrix(1, 0, 5, 5)
    true = geo.similarity_matrix(1, np.deg2rad(25), 3, -1)      # test -> anchor
    test = _sample(world, T_anchor_to_world @ true, h, w)
    cand = pc.Candidate(anchor, np.ones((h, w), bool), np.eye(3), {"k": 0})
    hyps = pc.canonicalize(test, np.ones((h, w), bool), [cand], (h, w), pc.CanonConfig(tau_c=0.9))
    best = hyps[0]
    assert best.valid
    err = np.abs(geo.apply(best.test_to_anchor, pc.grid_xy(h, w)) - geo.apply(true, pc.grid_xy(h, w)))
    assert np.median(err) < 0.75


def test_expanded_rotation_maps_back_to_original_pixels():
    img = np.zeros((112, 140, 3), np.uint8)
    img[30:34, 100:104] = 255
    canvas, M = pc.expanded_rotation(img, 90)
    ys, xs = np.nonzero(canvas[..., 0] > 128)
    back = geo.apply(M, np.stack([xs.mean(), ys.mean()])[None])[0]
    assert np.allclose(back, [101.5, 31.5], atol=1.0)
    assert canvas.shape[0] % 14 == 0 and canvas.shape[0] == canvas.shape[1]


def test_warp_tokens_identity():
    t = _world(10, 16)
    out, valid = pc.warp_tokens(t, np.eye(3), (10, 10))
    assert valid.all() and torch.allclose(out, t, atol=1e-5)


def test_foreground_sign_and_reliability():
    c = 16
    bg, fgv = F.normalize(torch.randn(c), dim=0), F.normalize(torch.randn(c), dim=0)
    t = bg.repeat(20, 20, 1)
    t[6:14, 6:14] = fgv
    t = (t + 0.01 * torch.randn(20, 20, c)).numpy()
    m, reliable = foreground_mask(fit_foreground([t]), t)
    assert reliable and m[10, 10] and not m[0, 0] and abs(m.mean() - 0.16) < 0.05


def test_local_scale_excludes_same_image_and_radius():
    world = _world(12, 32)
    tok = world.reshape(-1, 32)
    xy = pc.grid_xy(12, 12)
    s1 = local_scale(tok, np.zeros(len(tok), int), xy, k_sigma=1, r=2)
    assert np.all(s1 > 0.3)                                  # neighbours inside the radius are excluded
    two = torch.cat([tok, tok])
    s2 = local_scale(two, np.repeat([0, 1], len(tok)), np.concatenate([xy, xy]), k_sigma=1, r=2)
    assert np.allclose(s2, 0, atol=1e-5)                      # identical other image -> distance 0 then clipped


def test_scorer_window_fusion_and_topk():
    world = _world(10, 32)
    mem_tok = world.reshape(-1, 32)
    xy = pc.grid_xy(10, 10)
    mem = Memory(mem_tok, xy, np.ones(100, bool), np.ones(100))
    # test = memory with two tokens swapped: agnostic distance 0, position-aware distance > 0 at those tokens
    test = mem_tok.clone()
    test[[0, 99]] = test[[99, 0]]
    s = score_tokens(test, mem, [(xy, np.ones(100, bool))], w=1, gamma=1.0, calibrate=False)
    assert s.s_agn.max() < 1e-5 and s.fused[0] > 0.3 and s.fused[99] > 0.3 and s.fused[50] < 1e-5
    # a second hypothesis that explains the swap removes the position penalty (top-k = min over hypotheses)
    xy2 = xy.copy()
    xy2[[0, 99]] = xy[[99, 0]]
    s2 = score_tokens(test, mem, [(xy, np.ones(100, bool)), (xy2, np.ones(100, bool))], 1, 1.0, False)
    assert s2.fused.max() < 1e-5
    s3 = score_tokens(test, mem, [], 1, 1.0, False)          # no valid hypothesis -> agnostic only
    assert s3.fused.max() < 1e-5 and not s3.pos_used.any()
    assert abs(top_q_mean(np.arange(100.0), 1) - 99) < 1e-9


def test_instances_and_assignment():
    fg = np.zeros((12, 12), bool)
    fg[1:4, 1:4] = True
    fg[8:11, 8:11] = True
    fg[6, 0] = True                                          # too small (n_min = 4)
    inst = instances(fg)
    assert len(inst) == 2
    c = 16
    a, b = F.normalize(torch.randn(c), dim=0), F.normalize(torch.randn(c), dim=0)
    t = torch.zeros(12, 12, c)
    t[inst[0]] = a
    t[inst[1]] = b
    assert assign(t, inst[::-1], t, inst) == [1, 0]
