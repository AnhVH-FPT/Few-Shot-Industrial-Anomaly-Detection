"""Pose canonicalization (frozen plan Sections 2.2-2.3; amendment v4 draft Sections 10.2-10.3).

Token coordinates are (x, y) = (column, row) in token units; the centre of token (i, j) of a grid is (j, i).

Search hypotheses ("candidates") are support token grids, each with a transform ``to_anchor`` mapping candidate grid
coordinates to the anchor frame (the grid of the first support). With the amendment-v4 default, candidates are the
supports rotated offline by the eight C8 angles on an expanded square canvas (``expanded_rotation``); with the
original wording of Section 2.3 (ablation), the test image is rotated instead and each rotated test grid is
canonicalized against the unrotated supports (the caller composes the rotation).

For each test image the canonicalizer
1. ranks candidates by M = mean over foreground test tokens of the best cosine similarity to candidate foreground
   tokens and keeps the ``n_hypotheses`` best;
2. builds mutual nearest-neighbour correspondences (foreground only, similarity >= tau_c, at most m_max);
3. estimates a similarity by RANSAC (2-point samples, delta = 1.5 tokens, scale in [0.8, 1.25], Umeyama refit);
4. composes test -> candidate -> anchor transforms;
5. computes the confidence rho = inliers / correspondences; a hypothesis is valid if rho >= rho_min and it has at
   least 8 inliers;
6. maps every test token to its anchor coordinate u'(p) (exact coordinate mapping; tokens whose anchor coordinate
   falls outside the anchor grid are invalid). ``warp_tokens`` provides the feature-grid resampling variant.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import geometry as geo

PATCH = 14
MIN_INLIERS = 8


@dataclass
class Candidate:
    tokens: torch.Tensor          # (h, w, C) unit vectors
    fg: np.ndarray                # (h, w) bool
    to_anchor: np.ndarray         # 3 x 3, candidate grid coords -> anchor coords
    meta: dict = field(default_factory=dict)


@dataclass
class Hypothesis:
    meta: dict
    match_score: float
    n_corr: int
    n_inliers: int
    confidence: float
    valid: bool
    test_to_anchor: np.ndarray | None
    anchor_xy: np.ndarray | None = None      # (h*w, 2) anchor coordinates of the test tokens
    in_anchor: np.ndarray | None = None      # (h*w,) bool


@dataclass
class CanonConfig:
    tau_c: float = 0.5
    rho_min: float = 0.10
    n_hypotheses: int = 2
    m_max: int = 2000
    ransac_threshold: float = 1.5
    ransac_confidence: float = 0.999
    ransac_max_iters: int = 2000
    scale_range: tuple[float, float] = (0.8, 1.25)
    seed: int = 0


def grid_xy(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float64)


def pixel_to_token() -> np.ndarray:
    """Pixel (x, y) -> token coordinate; token j covers pixels [14 j, 14 j + 14) with centre 14 j + 7."""
    return np.array([[1 / PATCH, 0, -0.5], [0, 1 / PATCH, -0.5], [0, 0, 1.0]])


def expanded_rotation(img: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate ``img`` (already resized to the model resolution) about its centre on an expanded square canvas whose
    side is the image diagonal rounded up to a multiple of 14, padded with the median border colour.
    Returns (canvas, M) where M (3 x 3) maps canvas pixel coordinates to original image pixel coordinates."""
    h, w = img.shape[:2]
    side = int(np.ceil(np.hypot(h, w) / PATCH) * PATCH)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))
    ox, oy = (side - w) / 2, (side - h) / 2
    shift = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1.0]])
    rot = geo.rotation_about_center(angle_deg, (side / 2, side / 2))
    fwd = rot @ shift                                       # original pixel -> canvas pixel
    canvas = cv2.warpAffine(img, fwd[:2], (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=fill)
    return canvas, np.linalg.inv(fwd)


def candidate_transform(canvas_to_img_px: np.ndarray, img_to_anchor_tok: np.ndarray | None = None) -> np.ndarray:
    """Token-unit transform canvas grid -> anchor grid, given the pixel map canvas -> original support image and the
    token-unit transform original support grid -> anchor grid (identity for the anchor support)."""
    P = pixel_to_token()
    T = P @ canvas_to_img_px @ np.linalg.inv(P)
    return (img_to_anchor_tok if img_to_anchor_tok is not None else np.eye(3)) @ T


def mutual_nn(a: torch.Tensor, b: torch.Tensor, tau: float, m_max: int) -> tuple[np.ndarray, np.ndarray]:
    """a: (Na, C), b: (Nb, C) unit vectors -> mutual nearest-neighbour index pairs with similarity >= tau, the
    ``m_max`` most similar kept."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros(0, int), np.zeros(0, int)
    s = a.float() @ b.float().T
    best_b, ab = s.max(1)
    ba = s.argmax(0)
    ia = torch.arange(a.shape[0], device=a.device)
    keep = (ba[ab] == ia) & (best_b >= tau)
    ia, ib, sim = ia[keep], ab[keep], best_b[keep]
    if len(ia) > m_max:
        top = sim.topk(m_max).indices
        ia, ib = ia[top], ib[top]
    return ia.cpu().numpy(), ib.cpu().numpy()


def match_score(test_fg: torch.Tensor, cand_fg: torch.Tensor) -> float:
    if test_fg.shape[0] == 0 or cand_fg.shape[0] == 0:
        return -1.0
    return float((test_fg.float() @ cand_fg.float().T).max(1).values.mean())


def canonicalize(test_tokens: torch.Tensor, test_fg: np.ndarray, candidates: list[Candidate],
                 anchor_hw: tuple[int, int], cfg: CanonConfig) -> list[Hypothesis]:
    """Return the retained hypotheses (sorted by inlier count, best first)."""
    h, w, C = test_tokens.shape
    flat = test_tokens.reshape(-1, C)
    fg_idx = np.flatnonzero(test_fg.ravel())
    t_fg = flat[torch.as_tensor(fg_idx, device=flat.device)]
    xy_t = grid_xy(h, w)
    scored = []
    for c in candidates:
        ch, cw = c.tokens.shape[:2]
        c_idx = np.flatnonzero(c.fg.ravel())
        c_fg = c.tokens.reshape(-1, C)[torch.as_tensor(c_idx, device=flat.device)]
        scored.append((match_score(t_fg, c_fg), c, c_idx, c_fg, grid_xy(ch, cw)))
    scored.sort(key=lambda x: -x[0])
    rng = np.random.default_rng(cfg.seed)
    hyps = []
    for ms, c, c_idx, c_fg, xy_c in scored[:cfg.n_hypotheses]:
        ia, ib = mutual_nn(t_fg, c_fg, cfg.tau_c, cfg.m_max)
        src, dst = xy_t[fg_idx[ia]], xy_c[c_idx[ib]]
        r = geo.ransac_similarity(src, dst, cfg.ransac_threshold, cfg.ransac_confidence, cfg.ransac_max_iters,
                                  cfg.scale_range, rng)
        valid = r.T is not None and r.n_inliers >= MIN_INLIERS and r.confidence >= cfg.rho_min
        hyp = Hypothesis(c.meta, ms, len(ia), r.n_inliers, r.confidence, valid, None)
        if r.T is not None:
            T = c.to_anchor @ r.T
            hyp.test_to_anchor = T
            ax = geo.apply(T, xy_t)
            hyp.anchor_xy = ax
            hyp.in_anchor = ((ax[:, 0] >= -0.5) & (ax[:, 0] <= anchor_hw[1] - 0.5) &
                             (ax[:, 1] >= -0.5) & (ax[:, 1] <= anchor_hw[0] - 0.5))
        hyps.append(hyp)
    hyps.sort(key=lambda x: -x.n_inliers)
    return hyps


def warp_tokens(test_tokens: torch.Tensor, test_to_anchor: np.ndarray, anchor_hw: tuple[int, int]
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature-grid warping (plan Section 2.3 step 6): resample the test grid into the anchor frame by inverse
    mapping with bilinear interpolation of unit tokens, then renormalize. Returns (tokens (ha, wa, C), valid (ha, wa))."""
    h, w, C = test_tokens.shape
    ha, wa = anchor_hw
    inv = np.linalg.inv(test_to_anchor)
    src = geo.apply(inv, grid_xy(ha, wa))                       # anchor -> test coords
    gx = 2 * src[:, 0] / max(w - 1, 1) - 1
    gy = 2 * src[:, 1] / max(h - 1, 1) - 1
    grid = torch.tensor(np.stack([gx, gy], 1), dtype=torch.float32, device=test_tokens.device).view(1, ha, wa, 2)
    out = F.grid_sample(test_tokens.permute(2, 0, 1)[None].float(), grid, mode="bilinear", padding_mode="zeros",
                        align_corners=True)[0].permute(1, 2, 0)
    valid = torch.tensor((np.abs(gx) <= 1) & (np.abs(gy) <= 1), device=test_tokens.device).view(ha, wa)
    return F.normalize(out, dim=-1), valid
