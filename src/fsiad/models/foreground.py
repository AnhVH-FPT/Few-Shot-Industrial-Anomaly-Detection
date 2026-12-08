"""Foreground estimation on the token grid (frozen plan Section 2.1).

PCA is fitted on all support tokens; the first principal component score z(u) of a token grid has its sign chosen
so that the mean score of the border ring is negative; F = {u : z(u) > 0}, followed by a 3 x 3 binary closing.
The mask is reliable if its area fraction lies in [0.05, 0.95] and less than 50% of the border ring is foreground;
otherwise every token is treated as foreground.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

MIN_FRAC, MAX_FRAC, MAX_BORDER_FG = 0.05, 0.95, 0.5


@dataclass
class ForegroundModel:
    mean: np.ndarray       # (C,)
    axis: np.ndarray       # (C,) first principal direction


def fit_foreground(support_tokens: list[np.ndarray]) -> ForegroundModel:
    """support_tokens: list of (h, w, C) arrays."""
    X = np.concatenate([t.reshape(-1, t.shape[-1]) for t in support_tokens]).astype(np.float64)
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return ForegroundModel(mu, Vt[0])


def _border(h: int, w: int) -> np.ndarray:
    b = np.zeros((h, w), bool)
    b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
    return b


def foreground_mask(model: ForegroundModel, tokens: np.ndarray) -> tuple[np.ndarray, bool]:
    """tokens: (h, w, C) -> (mask (h, w) bool, reliable)."""
    h, w = tokens.shape[:2]
    z = ((tokens.reshape(-1, tokens.shape[-1]) - model.mean) @ model.axis).reshape(h, w)
    ring = _border(h, w)
    if z[ring].mean() > 0:
        z = -z
    m = ndimage.binary_closing(z > 0, structure=np.ones((3, 3), bool), border_value=0)
    m |= (z > 0) & ring            # closing with zero border must not erase border-touching foreground
    frac = float(m.mean())
    reliable = MIN_FRAC <= frac <= MAX_FRAC and float(m[ring].mean()) < MAX_BORDER_FG
    return (m, True) if reliable else (np.ones((h, w), bool), False)
