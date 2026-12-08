"""SubspaceAD (Lendering et al., CVPR 2026) re-implemented from the official code
(github.com/CLendering/SubspaceAD; Apache-2.0) at equal backbone size on the shared DINOv2 extractor.

Faithful to the official few-shot configuration (scripts/benchmark_few_shot.sh, scripts/backbone_ablation.sh):
* square resize to 448 x 448 (bicubic) and ImageNet normalization (Hugging Face Dinov2 processor, no crop);
* features: mean of raw (pre-LayerNorm) hidden states of the two "equivalent middle layers" the authors use for
  ViT-S/B (hidden_states[-4], hidden_states[-5] = outputs of blocks 9 and 8 of 12);
* 30 random-rotation augmentations per support (torchvision RandomRotation(0, 345), nearest, zero fill), disabled
  for ``transistor`` (official default);
* PCA (float64 covariance) retaining 99% explained variance; patch score = squared reconstruction residual;
* image score = mean of the top 1% of the 448 x 448 map (bilinear resize + 3 x 3 Gaussian blur, sigma 4).
The pixel map used for P-AUROC/AUPRO is produced by the shared harness (sigma_G = 4, plan Section 2.5).
Deviation: no Hugging Face ``transformers`` dependency; the hub DINOv2 weights are the same checkpoints.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from ..backbones.dinov2 import DINOv2Extractor, preprocess_square
from .base import Baseline, ScoreOutput, mean_top1p

LAYERS = {"vits14": (8, 7), "vitb14": (8, 7), "vitl14": (17, 16, 15, 14, 13)}  # 0-based block indices
NO_AUG = ("transistor",)


class SubspaceAD(Baseline):
    provenance = "re-implementation of official code (github.com/CLendering/SubspaceAD)"

    def __init__(self, variant: str = "vitb14", resolution: int = 448, aug_count: int = 30, ev: float = 0.99,
                 half: bool = True, device: str = "cuda", extractor: DINOv2Extractor | None = None):
        self.variant, self.resolution, self.aug_count, self.ev = variant, resolution, aug_count, ev
        self.half, self.device = half, device
        self.layers = LAYERS[variant]
        self.name = f"subspacead_{variant}"
        self.ext = extractor or DINOv2Extractor(variant, layers=self.layers, device=device, half=half)
        self.mu = self.comp = None

    def config(self) -> dict:
        return {"method": "SubspaceAD", "backbone": f"dinov2_{self.variant}", "resolution": self.resolution,
                "blocks_0based": list(self.layers), "layer_agg": "mean of raw hidden states", "aug_count": self.aug_count,
                "aug": "RandomRotation(0, 345)", "no_aug_categories": list(NO_AUG), "pca_ev": self.ev,
                "score": "squared reconstruction residual", "image_score": "mean top 1% of 448x448 map",
                "fp16": self.half, "provenance": self.provenance}

    def _tokens(self, img) -> tuple[torch.Tensor, tuple[int, int]]:
        x = preprocess_square(img, self.resolution)
        f = self.ext(x, layers=self.layers, norm=False)
        t = torch.stack([f[l][0] for l in self.layers]).mean(0)
        return t.reshape(-1, t.shape[-1]).double(), (t.shape[0], t.shape[1])

    def prepare_test(self, images, category):
        out = []
        for img in images:
            t, grid = self._tokens(img)
            out.append((t.float().cpu(), grid))
        return out

    def fit(self, supports, category, seed) -> None:
        torch.manual_seed(seed)  # drives torchvision's RandomRotation
        aug = T.RandomRotation(degrees=(0, 345)) if (self.aug_count > 0 and category not in NO_AUG) else None
        n, s1, s2 = 0, None, None   # streaming float64 moments (same estimator as the official two-pass PCA)
        for img in supports:
            pil = Image.fromarray(img)
            batch = [pil] + ([aug(pil) for _ in range(self.aug_count)] if aug else [])
            for p in batch:
                x = self._tokens(np.asarray(p))[0]
                s1 = x.sum(0) if s1 is None else s1 + x.sum(0)
                s2 = x.T @ x if s2 is None else s2 + x.T @ x
                n += x.shape[0]
        mu = s1 / n
        cov = (s2 - n * torch.outer(mu, mu)) / (n - 1)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order], evecs[:, order]
        cum = torch.cumsum(evals, 0) / evals.sum()
        k = int(torch.searchsorted(cum, torch.tensor([self.ev], dtype=cum.dtype, device=cum.device)).item()) + 1
        self.mu, self.comp, self.k = mu, evecs[:, :k].contiguous(), k

    def score(self, test_repr) -> ScoreOutput:
        scores, maps = [], []
        for tok, grid in test_repr:
            X = tok.to(self.device, torch.float64) - self.mu
            R = X - (X @ self.comp) @ self.comp.T
            d = (R ** 2).sum(1).float().cpu().numpy().reshape(grid)
            m = cv2.GaussianBlur(cv2.resize(d, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR), (3, 3), 4.0)
            scores.append(mean_top1p(m))
            maps.append(d)
        return ScoreOutput(np.asarray(scores), maps, extra={"pca_k": self.k})
