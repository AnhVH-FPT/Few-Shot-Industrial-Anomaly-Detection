"""Common interface and helpers of the Phase 2 baselines.

A baseline separates support-independent work (``prepare_test``: test-image features, computed once per
category by the final evaluation entry point) from the few-shot model (``fit`` on the K support images of one
seed) and scoring (``score``: patch-score grids and image scores). Test images are never seen by ``fit``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class ScoreOutput:
    image_scores: np.ndarray                 # (N,) image-level anomaly scores
    patch_maps: list[np.ndarray]             # N patch-score grids (h, w); upsampled + smoothed by the harness
    map_is_pixel: bool = False               # True if patch_maps are already at native resolution
    image_score_from_map: str | None = None  # "mtop1p": image score = mean of top 1% of the native-res map
    extra: dict = field(default_factory=dict)


class Baseline:
    name: str = "baseline"
    provenance: str = ""

    def config(self) -> dict:
        raise NotImplementedError

    def prepare_test(self, images: list[np.ndarray], category: str) -> Any:
        raise NotImplementedError

    def fit(self, supports: list[np.ndarray], category: str, seed: int) -> None:
        raise NotImplementedError

    def score(self, test_repr: Any) -> ScoreOutput:
        raise NotImplementedError


def mean_top1p(values: np.ndarray) -> float:
    """AnomalyDINO image score: mean of the top 1% values (max if fewer than 100 values)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    n = int(len(v) * 0.01)
    if n == 0:
        return float(v.max())
    return float(np.mean(np.sort(v)[::-1][:n]))


@torch.inference_mode()
def nn_min_cosine_distance(queries: torch.Tensor, memory: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """1 - max cosine similarity of every query to the memory; both inputs L2-normalized, same device/dtype."""
    out = torch.empty(queries.shape[0], device=queries.device, dtype=torch.float32)
    for i in range(0, queries.shape[0], chunk):
        sim = queries[i:i + chunk] @ memory.T
        out[i:i + chunk] = 1.0 - sim.max(dim=1).values.float()
    return out


@torch.inference_mode()
def nn_min_l2_distance(queries: torch.Tensor, memory: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Euclidean distance of every query to its nearest memory vector (float32)."""
    out = torch.empty(queries.shape[0], device=queries.device, dtype=torch.float32)
    m2 = (memory.float() ** 2).sum(1)
    for i in range(0, queries.shape[0], chunk):
        q = queries[i:i + chunk].float()
        d2 = (q ** 2).sum(1, keepdim=True) - 2.0 * q @ memory.float().T + m2[None]
        out[i:i + chunk] = d2.min(dim=1).values.clamp_min(0).sqrt()
    return out
