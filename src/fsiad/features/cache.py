"""Frozen DINOv2 feature cache (Phase 2, Step 2.2).

Only support and ``val_normal`` images are cached (CLAUDE.md §3: test features are computed by the final
evaluation entry point and never stored for selection code). Every entry is keyed by

    backbone variant | input resolution | preprocessing | layer set | image SHA-256

and holds the plan §1 layer-set token grid f(u) = normalize(mean_l normalize(f_l(u))) as an fp16 tensor of
shape (h, w, C). Entries are written atomically, so an interrupted build resumes cleanly with --auto-resume.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import torch

from ..utils.atomic_io import atomic_save_torch
from ..utils.paths import FEATURES, absolute

# Layer-set grid of the frozen plan (Section 3), as negative block indices.
LAYER_SETS = {
    "vits14": {"L12": (-1,), "L9-12": (-4, -3, -2, -1), "L6-12": (-7, -6, -5, -4, -3, -2, -1)},
    "vitb14": {"L12": (-1,), "L9-12": (-4, -3, -2, -1), "L6-12": (-7, -6, -5, -4, -3, -2, -1)},
    "vitl14": {"L24": (-1,), "L19-24": tuple(range(-6, 0)), "L13-24": tuple(range(-12, 0))},
}


@lru_cache(maxsize=None)
def image_sha256(relpath: str) -> str:
    h = hashlib.sha256()
    with open(absolute(relpath), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FeatureCache:
    def __init__(self, variant: str, resolution: int, preprocessing: str = "short_side", root: Path = FEATURES):
        self.variant, self.resolution, self.preprocessing = variant, int(resolution), preprocessing
        self.root = Path(root) / f"dinov2_{variant}_r{self.resolution}_{preprocessing}"

    def path(self, image: str, layer_set: str) -> Path:
        sha = image_sha256(image)
        return self.root / layer_set / sha[:2] / f"{sha}.pt"

    def has(self, image: str, layer_set: str) -> bool:
        return self.path(image, layer_set).is_file()

    def put(self, image: str, layer_set: str, tokens: torch.Tensor) -> Path:
        obj = {"image": image, "sha256": image_sha256(image), "variant": self.variant, "resolution": self.resolution,
               "preprocessing": self.preprocessing, "layer_set": layer_set,
               "layers": LAYER_SETS[self.variant][layer_set], "tokens": tokens.detach().to("cpu", torch.float16)}
        return atomic_save_torch(self.path(image, layer_set), obj)

    def get(self, image: str, layer_set: str) -> torch.Tensor | None:
        p = self.path(image, layer_set)
        if not p.is_file():
            return None
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if obj["sha256"] != image_sha256(image):  # pragma: no cover - would indicate a corrupted cache
            raise RuntimeError(f"feature cache key mismatch for {image}")
        return obj["tokens"]
