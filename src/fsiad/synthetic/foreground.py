"""DINOv2-PCA foreground masks for the synthetic proxy v1.1 (accepted proposal P2-4).

The v1.0 generator located objects with an Otsu threshold on the color distance to the border color. On some
categories (e.g., MVTec AD transistor), this marked the printed-circuit background as the object, so that
geometric anomalies were placed off the component. v1.1 uses the training-free masking rule of AnomalyDINO
(first principal component of last-block DINOv2 ViT-S/14 tokens at a 448-pixel short side, threshold 10,
sign chosen from the image center, dilation and closing). It is computed on val_normal images only.

Because GPU feature extraction is not guaranteed to be bit-identical across devices, the patch-grid mask is
stored in the recipe (as a hex bit string). Regeneration reads the stored mask, so a recipe reproduces exactly
on any machine.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from ..backbones.dinov2 import DINOv2Extractor, PATCH, preprocess_short_side

RES = 448
MIN_FRAC, MAX_FRAC = 0.05, 0.95   # reliability rule (as in v1.0): outside this range use the full image

_EXT: DINOv2Extractor | None = None


def _extractor() -> DINOv2Extractor:
    global _EXT
    if _EXT is None:
        _EXT = DINOv2Extractor("vits14", layers=(-1,), device="cuda" if torch.cuda.is_available() else "cpu",
                               half=torch.cuda.is_available())
    return _EXT


@torch.no_grad()
def dino_foreground_grid(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> boolean patch-grid mask (h, w)."""
    from ..baselines.anomalydino import background_mask
    ext = _extractor()
    g = ext.forward(preprocess_short_side(img, RES), layers=(-1,))[-1][0].cpu().numpy()
    h, w = g.shape[:2]
    return background_mask(g.reshape(h * w, -1), (h, w)).reshape(h, w)


def grid_to_pixels(grid: np.ndarray, hw: tuple[int, int]) -> tuple[np.ndarray, bool]:
    """Map the patch grid back to the original image frame; apply the reliability rule."""
    H, W = hw
    gh, gw = grid.shape
    s = RES / min(H, W)
    rh, rw = int(round(H * s)), int(round(W * s))          # resized frame; the grid covers its top-left crop
    full = np.zeros((rh, rw), np.uint8)
    full[:gh * PATCH, :gw * PATCH] = cv2.resize(grid.astype(np.uint8), (gw * PATCH, gh * PATCH),
                                                interpolation=cv2.INTER_NEAREST)
    m = cv2.resize(full, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    frac = float(m.mean())
    if not (MIN_FRAC <= frac <= MAX_FRAC):
        return np.ones((H, W), bool), False
    return m, True


def encode_grid(grid: np.ndarray) -> dict:
    bits = np.packbits(grid.astype(np.uint8).ravel())
    return {"shape": list(grid.shape), "bits": bits.tobytes().hex()}


def decode_grid(rec: dict) -> np.ndarray:
    h, w = rec["shape"]
    return np.unpackbits(np.frombuffer(bytes.fromhex(rec["bits"]), np.uint8))[:h * w].reshape(h, w).astype(bool)
