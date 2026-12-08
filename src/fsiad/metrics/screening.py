"""Batched screening metrics for hyper-parameter grids (plan Section 3; used by Phase 3 task 3.2 only).

The selection grid has thousands of configurations per (category, seed, K). Exact AUPRO at native resolution
(``fsiad.metrics.core``) is too slow to evaluate for every configuration, so selection is done in two stages:

1. **Screening** (this module): every configuration is scored with I-AUROC (exact, rank-based) and a reduced-resolution
   AUPRO@0.3: maps and masks are resized so that the shorter side is ``short_side`` pixels, the Gaussian smoothing
   sigma is scaled by the same factor, and scores are binned into ``n_bins`` per configuration.
2. **Exact re-evaluation** of the best screened configurations with ``fsiad.metrics.core`` at native resolution;
   the final choice uses only the exact values.

Screening values are never reported as results.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .core import integrate_to_limit
from .evaluate import GAUSSIAN_SIGMA


@dataclass
class ScreenTargets:
    labels: torch.Tensor          # (N, H', W') int64: 0 negative pixel, r >= 1 region id (global)
    n_regions: int
    out_hw: tuple[int, int]
    sigma: float                  # scaled Gaussian sigma
    region_area: torch.Tensor     # (R,)


def prepare_targets(masks: list[np.ndarray], short_side: int = 128, device: str = "cuda") -> ScreenTargets:
    H, W = masks[0].shape
    s = short_side / min(H, W)
    oh, ow = max(1, int(round(H * s))), max(1, int(round(W * s)))
    labs, nxt = [], 0
    for m in masks:
        mm = cv2.resize(np.asarray(m, np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST) > 0
        lab, n = ndimage.label(mm, structure=np.ones((3, 3), bool))
        lab[lab > 0] += nxt
        nxt += n
        labs.append(lab)
    lt = torch.as_tensor(np.stack(labs), device=device, dtype=torch.long)
    area = torch.bincount(lt.ravel(), minlength=nxt + 1)[1:].float()
    return ScreenTargets(lt, nxt, (oh, ow), GAUSSIAN_SIGMA * s, area)


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = max(1, int(np.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def upsample_maps(maps: torch.Tensor, tg: ScreenTargets) -> torch.Tensor:
    """maps: (C, N, h, w) patch grids -> (C, N, H', W') bilinear + scaled Gaussian smoothing."""
    C, N, h, w = maps.shape
    x = F.interpolate(maps.reshape(C * N, 1, h, w).float(), size=tg.out_hw, mode="bilinear", align_corners=False)
    k = _gauss_kernel(tg.sigma, x.device)
    r = (len(k) - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x.view(C, N, *tg.out_hw)


def screen_aupro(maps: torch.Tensor, tg: ScreenTargets, fpr_limit: float = 0.3, n_bins: int = 512) -> np.ndarray:
    """maps: (C, N, h, w) patch-score grids of C configurations -> (C,) screening AUPRO@fpr_limit."""
    up = upsample_maps(maps, tg)
    C = up.shape[0]
    flat = up.reshape(C, -1)
    lo, hi = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
    b = ((flat - lo) / (hi - lo).clamp_min(1e-12) * n_bins).long().clamp(0, n_bins - 1)
    lab = tg.labels.reshape(-1)
    neg = lab == 0
    off = torch.arange(C, device=up.device)[:, None] * n_bins
    neg_hist = torch.bincount((b[:, neg] + off).ravel(), minlength=C * n_bins).view(C, n_bins).float()
    R = tg.n_regions
    if R == 0:
        return np.full(C, np.nan)
    pos = ~neg
    reg = lab[pos] - 1
    idx = torch.arange(C, device=up.device)[:, None] * (R * n_bins) + reg[None, :] * n_bins + b[:, pos]
    reg_hist = torch.bincount(idx.ravel(), minlength=C * R * n_bins).view(C, R, n_bins).float()
    cov = torch.cumsum(reg_hist.flip(-1), -1) / tg.region_area[None, :, None]
    pro = cov.mean(1)
    fpr = torch.cumsum(neg_hist.flip(-1), -1) / neg_hist.sum(-1, keepdim=True).clamp_min(1)
    z = torch.zeros(C, 1, device=up.device)
    fpr, pro = torch.cat([z, fpr], 1).cpu().numpy(), torch.cat([z, pro], 1).cpu().numpy()
    return np.array([integrate_to_limit(fpr[c], pro[c], fpr_limit) / fpr_limit for c in range(C)])


def auroc_batch(scores: torch.Tensor, labels: np.ndarray) -> np.ndarray:
    """scores: (C, N), labels: (N,) {0, 1} -> (C,) AUROC (Mann-Whitney with average ranks for ties)."""
    y = torch.as_tensor(np.asarray(labels), device=scores.device).bool()
    n1, n0 = int(y.sum()), int((~y).sum())
    s = scores.double()
    order = s.argsort(1)
    ranks = torch.empty_like(s)
    ar = torch.arange(1, s.shape[1] + 1, device=s.device, dtype=s.dtype).expand_as(s)
    ranks.scatter_(1, order, ar)
    # average ranks over ties
    ss = s.gather(1, order)
    out = np.empty(s.shape[0])
    for c in range(s.shape[0]):
        vals, inv, cnt = torch.unique_consecutive(ss[c], return_inverse=True, return_counts=True)
        if len(vals) < s.shape[1]:
            cum = torch.cumsum(cnt, 0).double()
            avg = cum - (cnt.double() - 1) / 2
            r = torch.empty_like(ss[c])
            r[order[c]] = avg[inv]
        else:
            r = ranks[c]
        out[c] = float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return out
