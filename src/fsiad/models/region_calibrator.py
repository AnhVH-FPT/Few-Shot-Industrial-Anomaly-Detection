"""Local nominal scale sigma(m) for region-calibrated scores (frozen plan Section 2.6, P1).

* K >= 2: sigma(m) = distance from memory token m to its k_sigma-th nearest neighbour among memory tokens of
  *other* support images.
* K = 1: sigma(m) = distance to the k_sigma-th nearest neighbour among tokens of the same image whose native grid
  coordinates satisfy ||u(m') - u(m)||_inf > r.
* sigma is clipped to its [5th, 95th] percentile range over the memory of the category and seed.
Distances are cosine distances 1 - <a, b> of unit vectors. Computed in chunks to bound VRAM.
"""
from __future__ import annotations

import numpy as np
import torch

CLIP = (5.0, 95.0)


def local_scale(tokens: torch.Tensor, image_id: np.ndarray, grid_xy: np.ndarray, k_sigma: int, r: int,
                chunk: int = 2048) -> np.ndarray:
    """tokens: (N, C) unit; image_id: (N,) support index; grid_xy: (N, 2) native grid coordinates of each token."""
    n = tokens.shape[0]
    dev = tokens.device
    ids = torch.as_tensor(image_id, device=dev)
    xy = torch.as_tensor(grid_xy, device=dev, dtype=torch.float32)
    multi = len(np.unique(image_id)) >= 2
    out = torch.empty(n, device=dev)
    T = tokens.float()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = (1 - T[s:e] @ T.T).clamp_min(0)                      # (b, N)
        if multi:
            excl = ids[s:e, None] == ids[None, :]
        else:
            cheb = (xy[s:e, None, :] - xy[None, :, :]).abs().amax(-1)
            excl = cheb <= r
        d = d.masked_fill(excl, float("inf"))
        k = min(k_sigma, max(1, int((~excl).sum(1).min().item())))
        out[s:e] = d.topk(k, dim=1, largest=False).values[:, -1]
    sig = out.cpu().numpy()
    lo, hi = np.percentile(sig[np.isfinite(sig)], CLIP)
    return np.clip(sig, lo, hi)
