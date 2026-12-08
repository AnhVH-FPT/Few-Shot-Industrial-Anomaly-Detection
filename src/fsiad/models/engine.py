"""End-to-end engine of the proposed method (frozen plan Sections 2-3; amendment v4, Section 10).

The engine separates three stages so that hyper-parameter grids can be evaluated without repeating work:

1. ``prepare_images`` / ``prepare_supports``: resize (shorter side 448, crop to multiples of 14), one backbone pass
   per image giving every block set of the grid, and (supports only) the eight C8 rotations on an expanded canvas
   (amendment v4, Section 10.3: offline support rotation).
2. ``Context``: for a fixed (K, block set L) the foreground model, memory, canonicalization hypotheses of the
   supports and of every test image for each tau_c (RANSAC results do not depend on rho_min, which only gates).
3. ``patch_scores``: for (tau_c, rho_min, w) the position-agnostic and position-aware distances and their memory
   arg-minima; ``fuse`` then applies region calibration (k_sigma, r) and the fusion weight gamma.

Variants of the ablation (plan Section 6.2): (a) ``s_agn`` uncalibrated; (c) fused uncalibrated; (e) fused
calibrated (full model).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..backbones.dinov2 import PATCH, DINOv2Extractor, _normalize, _pil_to_tensor
from . import geometry as geo
from . import pose_canonicalizer as pc
from .foreground import fit_foreground, foreground_mask
from .instance_matcher import assign, instances, uses_instances
from .region_calibrator import local_scale

RESOLUTION = 448
# Block sets of the selection grid (plan Section 3) for 12-block ViT-S/B, as 0-based block indices.
LAYER_SETS_12 = {"12": (11,), "9-12": (8, 9, 10, 11), "6-12": (5, 6, 7, 8, 9, 10, 11)}
C8 = tuple(45.0 * i for i in range(8))


def resize_rgb(img: np.ndarray, short_side: int = RESOLUTION) -> np.ndarray:
    pil = Image.fromarray(img)
    w, h = pil.size
    nw, nh = (short_side, int(short_side * h / w)) if w <= h else (int(short_side * w / h), short_side)
    arr = np.asarray(pil.resize((nw, nh), Image.BICUBIC, reducing_gap=None))
    return np.ascontiguousarray(arr[:nh - nh % PATCH, :nw - nw % PATCH])


@torch.inference_mode()
def extract(ext: DINOv2Extractor, imgs: list[np.ndarray], layer_sets: dict, batch: int = 16) -> dict:
    """imgs: resized RGB arrays of equal size -> {L: (B, h, w, C) fp16 unit tokens} (plan Section 1 fusion)."""
    blocks = tuple(sorted({b for v in layer_sets.values() for b in v}))
    out = {L: [] for L in layer_sets}
    for s in range(0, len(imgs), batch):
        x = torch.stack([_normalize(_pil_to_tensor(Image.fromarray(i))) for i in imgs[s:s + batch]])
        f = ext(x, layers=blocks, norm=True)
        for L, bl in layer_sets.items():
            t = F.normalize(torch.stack([F.normalize(f[b], dim=-1) for b in bl]).mean(0), dim=-1)
            out[L].append(t.half())
    return {L: torch.cat(v) for L, v in out.items()}


@dataclass
class SupportData:
    resized: list[np.ndarray]
    native: dict                     # L -> (K, h, w, C)
    canvas: dict                     # L -> (K, 8, hc, wc, C)
    canvas_to_native: list[list[np.ndarray]]   # [k][a] token-unit transform canvas grid -> native support grid


def prepare_supports(ext, imgs: list[np.ndarray], layer_sets: dict) -> SupportData:
    res = [resize_rgb(i) for i in imgs]
    native = extract(ext, res, layer_sets)
    canv, mats = [], []
    for r in res:
        cs, ms = [], []
        for a in C8:
            c, M = pc.expanded_rotation(r, a)
            cs.append(c)
            ms.append(pc.candidate_transform(M))
        canv.append(cs)
        mats.append(ms)
    flat = extract(ext, [c for cs in canv for c in cs], layer_sets)
    canvas = {L: v.view(len(res), len(C8), *v.shape[1:]) for L, v in flat.items()}
    return SupportData(res, native, canvas, mats)


@dataclass
class HypRecord:
    k: int                    # support index of the candidate
    angle: float
    T_native: np.ndarray | None   # test grid -> native grid of support k
    n_inliers: int
    confidence: float
    inside_mask: np.ndarray | None = None   # restrict to these test tokens (instances); None = all


@dataclass
class Context:
    K: int
    L: str
    grid_hw: tuple[int, int]
    support_hyps: dict = field(default_factory=dict)      # tau -> list over k>=1 of HypRecord | None
    test_hyps: dict = field(default_factory=dict)         # tau -> list over images of list[HypRecord]
    mem_tokens: torch.Tensor | None = None
    mem_native_xy: np.ndarray | None = None
    mem_image: np.ndarray | None = None
    multi_instance: bool = False


def _cands(sup: SupportData, L: str, K: int, fgm, inst_override=None) -> list[pc.Candidate]:
    out = []
    for k in range(K):
        for ai, a in enumerate(C8):
            tok = sup.canvas[L][k, ai]
            fg, _ = foreground_mask(fgm, tok.float().cpu().numpy())
            out.append(pc.Candidate(tok, fg, sup.canvas_to_native[k][ai], {"k": k, "angle": a, "ai": ai}))
    return out


def _records(hyps: list[pc.Hypothesis], inside=None) -> list[HypRecord]:
    return [HypRecord(h.meta["k"], h.meta["angle"], h.test_to_anchor, h.n_inliers, h.confidence, inside) for h in hyps]


def build_context(sup: SupportData, test_tokens: torch.Tensor, K: int, L: str, taus, dataset: str, category: str,
                  seed: int = 0, n_hyp: int = 2) -> Context:
    """test_tokens: (N, h, w, C) for block set L. Runs every canonicalization needed for the given tau_c values."""
    h, w = sup.native[L].shape[1:3]
    nat = sup.native[L][:K]
    fgm = fit_foreground([t.float().cpu().numpy() for t in nat])
    ctx = Context(K, L, (h, w), multi_instance=uses_instances(dataset, category))
    ctx.mem_tokens = nat.reshape(-1, nat.shape[-1])
    xy = pc.grid_xy(h, w)
    ctx.mem_native_xy = np.concatenate([xy] * K)
    ctx.mem_image = np.repeat(np.arange(K), h * w)
    cands = _cands(sup, L, K, fgm)
    anchor_cands = [c for c in cands if c.meta["k"] == 0]
    test_fg = [foreground_mask(fgm, t.float().cpu().numpy()) for t in test_tokens]
    for tau in taus:
        cfg = pc.CanonConfig(tau_c=tau, rho_min=0.0, n_hypotheses=n_hyp, seed=seed)
        sh = [None]
        if K >= 2 and not ctx.multi_instance:
            for k in range(1, K):
                fk, _ = foreground_mask(fgm, nat[k].float().cpu().numpy())
                hy = pc.canonicalize(nat[k], fk, anchor_cands, (h, w), cfg)
                sh.append(_records(hy)[0] if hy else None)
        ctx.support_hyps[tau] = sh
        per_img = []
        for t, (fg, rel) in zip(test_tokens, test_fg):
            if ctx.multi_instance and rel:
                recs = []
                tinst = instances(fg)
                for im in tinst:
                    ic = []
                    for c in cands:
                        ci = instances(c.fg)
                        if not ci:
                            continue
                        j = assign(t, [im], c.tokens, ci)[0]
                        ic.append(pc.Candidate(c.tokens, ci[j], c.to_anchor, c.meta))
                    hy = pc.canonicalize(t, im, ic, (h, w), cfg)
                    recs += _records(hy, im.ravel())
                per_img.append(recs)
            else:
                per_img.append(_records(pc.canonicalize(t, fg, cands, (h, w), cfg)))
        ctx.test_hyps[tau] = per_img
    return ctx


def memory_layout(ctx: Context, tau: float, rho: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list, list]:
    """Anchor coordinates, reliability and frame of every memory token, and the support-to-anchor transforms.
    Plan 2.2: a support whose alignment fails keeps the identity and is position-unreliable. Multi-instance
    categories: every support is its own frame (instances are aligned within a support, plan 2.4)."""
    K, (h, w) = ctx.K, ctx.grid_hw
    A, frame, rel = [np.eye(3)], [0], [True]
    for k in range(1, K):
        if ctx.multi_instance:
            A.append(np.eye(3)); frame.append(k); rel.append(True)
            continue
        r = ctx.support_hyps[tau][k]
        ok = r is not None and r.T_native is not None and r.n_inliers >= pc.MIN_INLIERS and r.confidence >= rho
        A.append(r.T_native if ok else np.eye(3)); frame.append(0 if ok else k); rel.append(bool(ok))
    xy = pc.grid_xy(h, w)
    axy = np.concatenate([geo.apply(A[k], xy) for k in range(K)])
    return axy, np.repeat(rel, h * w), np.repeat(frame, h * w), A, frame


def test_hyp_xy(ctx: Context, recs: list[HypRecord], A: list, frames: list, rho: float) -> list[tuple]:
    """Valid hypotheses of one test image as (anchor_xy, inside, frame) tuples."""
    h, w = ctx.grid_hw
    xy = pc.grid_xy(h, w)
    out = []
    for r in recs:
        if r.T_native is None or r.n_inliers < pc.MIN_INLIERS or r.confidence < rho:
            continue
        k = r.k
        T, fr = (r.T_native, k) if ctx.multi_instance else (A[k] @ r.T_native, frames[k])
        ax = geo.apply(T, xy)
        inside = (ax[:, 0] >= -0.5) & (ax[:, 0] <= w - 0.5) & (ax[:, 1] >= -0.5) & (ax[:, 1] <= h - 0.5)
        if r.inside_mask is not None:
            inside &= r.inside_mask
        out.append((ax, inside, fr))
    return out


@torch.inference_mode()
def distances(test: torch.Tensor, ctx: Context, axy: np.ndarray, rel: np.ndarray, frame: np.ndarray,
              hyps: list[tuple], ws) -> dict:
    """test: (P, C). Returns d_agn, m_agn and, per w, d_pos, m_pos, used (torch, on the test device)."""
    dev = test.device
    d = (1 - test.float() @ ctx.mem_tokens.float().T).clamp_min(0)
    d_agn, m_agn = d.min(1)
    out = {"d_agn": d_agn, "m_agn": m_agn}
    mxy = torch.as_tensor(axy, device=dev, dtype=torch.float32)
    relt = torch.as_tensor(rel, device=dev)
    frt = torch.as_tensor(frame, device=dev)
    P = test.shape[0]
    for w in ws:
        best = torch.full((P,), float("inf"), device=dev)
        arg = torch.zeros(P, dtype=torch.long, device=dev)
        for ax, inside, fr in hyps:
            pxy = torch.as_tensor(ax, device=dev, dtype=torch.float32)
            ok = relt & (frt == fr)
            win = ((pxy[:, None, :] - mxy[None]).abs().amax(-1) <= w) & ok[None] & torch.as_tensor(inside, device=dev)[:, None]
            v, a = d.masked_fill(~win, float("inf")).min(1)
            better = v < best
            best = torch.where(better, v, best)
            arg = torch.where(better, a, arg)
        has = torch.isfinite(best)
        out[w] = (torch.where(has, best, d_agn), torch.where(has, arg, m_agn), has)
    return out


def sigma_for(ctx: Context, k_sigma: int, r: int) -> np.ndarray:
    return local_scale(ctx.mem_tokens, ctx.mem_image, ctx.mem_native_xy, k_sigma, r)


def fuse(d_agn, m_agn, d_pos, m_pos, used, sigma: torch.Tensor | None, gamma: float):
    """Plan 2.5 fusion; sigma None -> uncalibrated. All inputs torch tensors on one device."""
    if sigma is None:
        ca, cp = d_agn, d_pos
    else:
        ca, cp = d_agn / (sigma[m_agn] + 1e-6), d_pos / (sigma[m_pos] + 1e-6)
    return torch.where(used, torch.maximum(ca, gamma * cp), ca)


def top_q(scores: torch.Tensor, q: float) -> torch.Tensor:
    """scores: (..., P) -> mean of the top-q% along the last axis."""
    n = max(1, int(np.ceil(scores.shape[-1] * q / 100.0)))
    return scores.topk(n, dim=-1).values.mean(-1)
