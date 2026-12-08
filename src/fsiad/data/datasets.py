"""PyTorch datasets built on the unified manifests and fixed splits.

``SupportSet`` and ``ValNormalSet`` read only training normals named in a split
file. ``LockedTestSet`` refuses to instantiate unless the caller explicitly
acknowledges final evaluation (``i_am_final_evaluation=True``), which makes
accidental test-set access during tuning a loud error rather than a silent leak.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image

from ..utils.paths import absolute
from .manifest import Sample, read_manifest
from ..utils.paths import SPLITS
from .splits import load_split

try:
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    Dataset = object  # type: ignore[misc,assignment]


def _load_rgb(path: str) -> Image.Image:
    return Image.open(absolute(path)).convert("RGB")


def _load_mask(path: str, size_wh: tuple[int, int]) -> np.ndarray:
    if not path:
        return np.zeros((size_wh[1], size_wh[0]), dtype=np.uint8)
    m = np.array(Image.open(absolute(path)))
    if m.ndim == 3:
        m = m.max(axis=2)
    return (m > 0).astype(np.uint8)


class _ImageList(Dataset):
    def __init__(self, images: list[str], transform: Callable | None = None):
        self.images = list(images)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img = _load_rgb(self.images[i])
        return (self.transform(img) if self.transform else img), self.images[i]


class SupportSet(_ImageList):
    def __init__(self, dataset: str, category: str, k: int, seed: int, transform=None, splits_dir=SPLITS):
        sp = load_split(dataset, k, seed, splits_dir)
        super().__init__(sp["categories"][category]["support"], transform)


class ValNormalSet(_ImageList):
    def __init__(self, dataset: str, category: str, seed: int, transform=None, splits_dir=SPLITS, k_ref: int = 1):
        sp = load_split(dataset, k_ref, seed, splits_dir)
        super().__init__(sp["categories"][category]["val_normal"], transform)


class LockedTestSet(Dataset):
    def __init__(self, manifest_path: str, category: str, transform=None, mask_transform=None, *, i_am_final_evaluation: bool = False):
        if not i_am_final_evaluation:
            raise PermissionError(
                "The test split is locked (CLAUDE.md §3). Instantiate LockedTestSet only from the final "
                "evaluation entry point with i_am_final_evaluation=True."
            )
        self.rows: list[Sample] = [r for r in read_manifest(manifest_path) if r.category == category and r.split == "test"]
        self.transform = transform
        self.mask_transform = mask_transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = _load_rgb(r.image)
        mask = _load_mask(r.mask, img.size)
        if self.transform:
            img = self.transform(img)
        if self.mask_transform:
            mask = self.mask_transform(mask)
        return img, mask, r.label, r.image
