"""AnomalyDINO (Damm et al., WACV 2025) re-implemented from the official code (github.com/dammsi/AnomalyDINO,
commit recorded in baseline_availability.json; Apache-2.0), on the shared DINOv2 extractor.

Faithful to the official ``run_anomaly_detection``:
* preprocessing: shorter side -> 448 (bicubic, antialias), ImageNet normalization, crop to multiples of 14;
* features: last block with the final LayerNorm, L2-normalized; kNN with k = 1 and cosine distance
  (official: faiss L2 on normalized vectors divided by 2, which equals 1 - cosine similarity);
* zero-shot test masking (first PCA component > 10, border test, 3x3 dilation + closing) for the categories
  selected by the authors' masking test; reference images are not masked (official default);
* "agnostic" mode: each support is augmented with rotations {0, 45, ..., 315} degrees (cv2.warpAffine about the
  center, BORDER_REFLECT_101); "no_aug" mode (= official "masking_only"): no rotation;
* image score: mean of the top 1% patch distances over the full grid (masked patches count as 0).
Deviation: the masking PCA uses the exact SVD solver instead of the randomized one, for bit-level determinism.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from ..backbones.dinov2 import DINOv2Extractor, preprocess_short_side
from .base import Baseline, ScoreOutput, mean_top1p, nn_min_cosine_distance

ROTATIONS = (0, 45, 90, 135, 180, 225, 270, 315)
# Official masking defaults ("agnostic" / "masking_only" preprocessing), src/utils.py get_dataset_info.
MASKING = {
    "mvtec_ad": {"bottle": False, "cable": False, "capsule": True, "carpet": False, "grid": False, "hazelnut": True,
                 "leather": False, "metal_nut": False, "pill": True, "screw": True, "tile": False, "toothbrush": True,
                 "transistor": False, "wood": False, "zipper": False},
    "visa": {c: True for c in ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
                               "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")},
    # MPDD has no official AnomalyDINO masking default; masking is disabled (documented deviation, Phase 2.8).
    "mpdd": {c: False for c in ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")},
    # MVTec AD 2: no official default; masking off for all categories (plan v6, Section 12.3).
    "mvtec_ad_2": {c: False for c in ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")},
}


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    center = tuple(np.array(img.shape[1::-1]) / 2)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, rot, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT)


def background_mask(tokens: np.ndarray, grid: tuple[int, int], threshold: float = 10.0, kernel: int = 3,
                    border: float = 0.2) -> np.ndarray:
    """Official zero-shot masking on last-block tokens (N, C) -> boolean (N,)."""
    pc = PCA(n_components=1, svd_solver="full").fit_transform(tokens.astype(np.float32))
    return _mask_from_component(pc, grid, threshold, kernel, border)


@torch.inference_mode()
def first_component_gpu(tokens: torch.Tensor, max_iter: int = 300, tol: float = 1e-6) -> np.ndarray:
    """Projection on the first principal component, computed on the device of ``tokens`` (accepted proposal P4-4).

    Power iteration on the centered Gram matrix with a fixed start vector; if it has not converged after ``max_iter``
    steps, the exact symmetric eigensolver is used. The sign follows scikit-learn: the loading with the largest absolute
    value is positive."""
    x = tokens.to(torch.float64)
    x = x - x.mean(0, keepdim=True)
    c = x.T @ x
    v = c[:, torch.argmax(torch.diagonal(c))]
    v = v / v.norm()
    done = False
    for i in range(0, max_iter, 10):                      # convergence is read every 10 steps: each read synchronizes
        for _ in range(9):
            v = c @ v
            v = v / v.norm()
        w = c @ v
        w = w / w.norm()
        done = bool((w - v).norm() < tol)
        v = w
        if done:
            break
    if not done:
        v = torch.linalg.eigh(c)[1][:, -1]
    v = v * torch.sign(v[torch.argmax(v.abs())])
    return (x @ v).to(torch.float32).cpu().numpy()[:, None]


def background_mask_gpu(tokens: torch.Tensor, grid: tuple[int, int], threshold: float = 10.0, kernel: int = 3,
                        border: float = 0.2) -> np.ndarray:
    """Same rule as ``background_mask`` with the principal component computed on the GPU. Not used by any Phase 2-5
    accuracy result; those keep the CPU version."""
    return _mask_from_component(first_component_gpu(tokens), grid, threshold, kernel, border)


def _mask_from_component(pc: np.ndarray, grid: tuple[int, int], threshold: float, kernel: int, border: float) -> np.ndarray:
    mask = pc > threshold
    m = mask.reshape(grid)[int(grid[0] * border):int(grid[0] * (1 - border)), int(grid[1] * border):int(grid[1] * (1 - border))]
    if m.sum() <= m.size * 0.35:
        mask = -pc > threshold
    k = np.ones((kernel, kernel), np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8).reshape(grid), k).astype(bool)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    return mask.reshape(-1)


class AnomalyDINO(Baseline):
    provenance = "re-implementation of official code (github.com/dammsi/AnomalyDINO)"

    def __init__(self, variant: str = "vits14", mode: str = "agnostic", resolution: int = 448, dataset: str = "mvtec_ad",
                 half: bool = True, device: str = "cuda", extractor: DINOv2Extractor | None = None, gpu_mask: bool = False):
        assert mode in ("agnostic", "no_aug")
        self.gpu_mask = gpu_mask
        self.variant, self.mode, self.resolution, self.dataset = variant, mode, resolution, dataset
        self.half, self.device = half, device
        self.name = f"anomalydino_{variant}_{mode}"
        self.ext = extractor or DINOv2Extractor(variant, layers=(-1,), device=device, half=half)
        self.memory: torch.Tensor | None = None

    def config(self) -> dict:
        return {"method": "AnomalyDINO", "backbone": f"dinov2_{self.variant}", "resolution": self.resolution,
                "mode": self.mode, "rotations": list(ROTATIONS) if self.mode == "agnostic" else [0],
                "masking_test_images": MASKING[self.dataset], "knn": "1-NN cosine", "image_score": "mean top 1%",
                "fp16": self.half, "provenance": self.provenance}

    def _tokens(self, img: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        x = preprocess_short_side(img, self.resolution)
        t = self.ext(x, layers=(-1,), norm=True)[-1][0]
        return t.reshape(-1, t.shape[-1]), (t.shape[0], t.shape[1])

    def mask(self, t: torch.Tensor, grid: tuple[int, int]) -> np.ndarray:
        return background_mask_gpu(t, grid) if self.gpu_mask else background_mask(t.cpu().numpy(), grid)

    def prepare_test(self, images: list[np.ndarray], category: str):
        use_mask = MASKING[self.dataset].get(category, False)
        reps = []
        for img in images:
            t, grid = self._tokens(img)
            mask = self.mask(t, grid) if use_mask else np.ones(t.shape[0], bool)
            reps.append((F.normalize(t, dim=-1).to(torch.float16).cpu(), grid, mask))
        return reps

    def fit(self, supports: list[np.ndarray], category: str, seed: int) -> None:
        feats = []
        for img in supports:
            for ang in (ROTATIONS if self.mode == "agnostic" else (0,)):
                t, _ = self._tokens(rotate_image(img, ang) if ang else img)
                feats.append(F.normalize(t, dim=-1))
        self.memory = torch.cat(feats).to(self.device, torch.float16)

    def score(self, test_repr) -> ScoreOutput:
        scores, maps = [], []
        for tok, grid, mask in test_repr:
            d = np.zeros(tok.shape[0], np.float32)
            sel = torch.from_numpy(mask)
            if sel.any():
                d[mask] = nn_min_cosine_distance(tok[sel].to(self.device), self.memory).cpu().numpy()
            scores.append(mean_top1p(d))
            maps.append(d.reshape(grid))
        return ScoreOutput(np.asarray(scores), maps)
