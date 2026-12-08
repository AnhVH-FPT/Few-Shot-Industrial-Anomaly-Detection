"""Instance separation for multi-instance categories (frozen plan Section 2.4).

Instances are the 8-connected components of the reliable foreground mask with at least n_min tokens. Each test
instance is assigned to the support instance with the highest cosine similarity of mean (normalized) instance
tokens. Only the fixed category list uses this step.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

MULTI_INSTANCE = {"visa": ("capsules", "macaroni2", "candle")}
N_MIN = 4


def uses_instances(dataset: str, category: str) -> bool:
    return category in MULTI_INSTANCE.get(dataset, ())


def instances(fg: np.ndarray, n_min: int = N_MIN) -> list[np.ndarray]:
    lab, n = ndimage.label(fg, structure=np.ones((3, 3), bool))
    out = [lab == i for i in range(1, n + 1)]
    return [m for m in out if m.sum() >= n_min]


def mean_token(tokens: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    idx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=tokens.device)
    return F.normalize(tokens.reshape(-1, tokens.shape[-1])[idx].float().mean(0), dim=0)


def assign(test_tokens: torch.Tensor, test_inst: list[np.ndarray], sup_tokens: torch.Tensor,
           sup_inst: list[np.ndarray]) -> list[int]:
    """Index of the best support instance for each test instance (-1 if the support has no instance)."""
    if not sup_inst:
        return [-1] * len(test_inst)
    S = torch.stack([mean_token(sup_tokens, m) for m in sup_inst])
    return [int((S @ mean_token(test_tokens, m)).argmax()) for m in test_inst]
