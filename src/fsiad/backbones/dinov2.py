"""Frozen DINOv2 patch-feature extractor.

Loads official weights via ``torch.hub`` (facebookresearch/dinov2) from the project-local hub
directory ``data/weights/torch_hub`` (see fsiad.utils.paths.TORCH_HUB), so no network access is needed
once the folder is copied. Returns patch tokens of selected transformer blocks, in fp16 on GPU by
default to respect the 8 GB VRAM budget. Layer choice must be made on val_normal / synthetic
validation data only (CLAUDE.md §3).

Two input pipelines are provided:

* ``preprocess_short_side``: resize the shorter side to R (bicubic, antialiased), normalize with the
  ImageNet statistics and crop the bottom/right remainder so that both sides are multiples of 14.
  This is the pipeline of the official AnomalyDINO code and the one fixed in the research plan (§1).
* ``preprocess_square``: resize to R x R (bicubic), as in the official SubspaceAD code.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..utils.paths import TORCH_HUB

HUB_REPO = "facebookresearch/dinov2"
VARIANTS = {"vits14": "dinov2_vits14", "vitb14": "dinov2_vitb14", "vitl14": "dinov2_vitl14",
            "vits14_reg": "dinov2_vits14_reg", "vitb14_reg": "dinov2_vitb14_reg", "vitl14_reg": "dinov2_vitl14_reg"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH = 14


def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img)
    return Image.open(img).convert("RGB")


def _normalize(t: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def preprocess_short_side(img, short_side: int = 448, patch: int = PATCH) -> torch.Tensor:
    """AnomalyDINO pipeline: shorter side -> ``short_side`` (bicubic, antialias), crop to a multiple of ``patch``."""
    pil = _to_pil(img)
    w, h = pil.size
    nw, nh = (short_side, int(short_side * h / w)) if w <= h else (int(short_side * w / h), short_side)
    pil = pil.resize((nw, nh), Image.BICUBIC, reducing_gap=None)
    t = _normalize(_pil_to_tensor(pil))
    hh, ww = t.shape[1] - t.shape[1] % patch, t.shape[2] - t.shape[2] % patch
    return t[:, :hh, :ww]


def preprocess_square(img, size: int = 448) -> torch.Tensor:
    """SubspaceAD pipeline: resize to ``size`` x ``size`` (bicubic)."""
    pil = _to_pil(img).resize((size, size), Image.BICUBIC)
    return _normalize(_pil_to_tensor(pil))


class DINOv2Extractor(torch.nn.Module):
    def __init__(self, variant: str = "vits14", layers: tuple[int, ...] = (-1,), device: str = "cuda", half: bool = True):
        super().__init__()
        torch.hub.set_dir(str(TORCH_HUB))   # project-local hub: code + weights travel with the folder
        self.model = torch.hub.load(str(TORCH_HUB / "facebookresearch_dinov2_main"), VARIANTS[variant],
                                    source="local", trust_repo=True).eval().to(device)
        if half and device.startswith("cuda"):
            self.model = self.model.half()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.variant = variant
        self.layers = tuple(layers)
        self.device = device
        self.half = half and device.startswith("cuda")
        self.patch = PATCH
        self.n_blocks = len(self.model.blocks)

    def block_index(self, layer: int) -> int:
        return layer if layer >= 0 else self.n_blocks + layer

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, layers: tuple[int, ...] | None = None, norm: bool = True) -> dict[int, torch.Tensor]:
        """x: (B, 3, H, W) normalized, H and W multiples of 14 -> {layer: (B, h, w, C)} in float32.

        ``norm=True`` applies the final LayerNorm to every requested block (AnomalyDINO convention);
        ``norm=False`` returns raw residual-stream outputs (Hugging Face ``hidden_states`` convention).
        """
        layers = tuple(layers) if layers is not None else self.layers
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.to(self.device, dtype=torch.float16 if self.half else torch.float32)
        idx = [self.block_index(l) for l in layers]
        outs = self.model.get_intermediate_layers(x, n=idx, reshape=True, norm=norm)
        return {l: o.permute(0, 2, 3, 1).float() for l, o in zip(layers, outs)}

    @torch.inference_mode()
    def fused(self, x: torch.Tensor, layers: tuple[int, ...]) -> torch.Tensor:
        """Plan §1 layer-set token: normalize(mean_l normalize(f_l)) -> (B, h, w, C), unit norm."""
        feats = self.forward(x, layers=layers, norm=True)
        stack = torch.stack([F.normalize(feats[l], dim=-1) for l in layers]).mean(0)
        return F.normalize(stack, dim=-1)


def resize_to_patch_multiple(x: torch.Tensor, short_side: int, patch: int = PATCH) -> torch.Tensor:
    h, w = x.shape[-2:]
    s = short_side / min(h, w)
    nh, nw = max(patch, round(h * s / patch) * patch), max(patch, round(w * s / patch) * patch)
    return F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
