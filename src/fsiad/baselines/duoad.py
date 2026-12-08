"""DuoAD (Tang et al., 2026; arXiv 2607.23924), re-implemented from the official release code.

Official code: github.com/inventec-ai-center/DuoAD (AGPL-3.0), read under data/archives/baseline_code/DuoAD and
never executed (CLAUDE.md §7). The re-implementation follows the release pipeline `DuoADPipeline`
(pipeline_attentionad.py, built on PatchIAD and PatchEAD) with the README defaults for DINOv2:

* square 448 x 448 input (bicubic, ImageNet normalization, no center crop);
* patch features of blocks 8, 10 and 12 (1-based), each after the final LayerNorm (HF ``apply_layernorm``);
* per layer, cosine similarity clamped to [-1, 1] and mapped to [0, 1]; patch anomaly = 1 - max similarity over the
  prompt bank (``similarity_aggregation="max"``); layer maps averaged (``score_avg``);
* saliency from the last-layer [CLS] attention (head mean, min-max normalized, ``(a - mean(a) + 1).clamp(min=0)``);
  the saliency-weighted map is the anomaly map, and the image score is the mean of its top 1% patches (``top1``);
* ``augmentation_mode="auto"``: the CLS-similarity test of ``analyze_augmentation`` (rotation tolerance 0.017,
  flip tolerance 0.003) selects all-angle rotations, 90-degree rotations and/or horizontal flips of the prompts.

Deviations (documented in baseline_availability.json):
1. Backbone: DINOv2 ViT-B/14 *without* registers (local, verified weights); the release example uses the
   Hugging Face ``dinov2-with-registers-base``. The saliency therefore skips one prefix token instead of five.
2. Augmentation analysis runs on the K support images of the unit. The release default analyses 30 *test* images
   (transductive, forbidden by CLAUDE.md §3.4), and its "train" option draws 30 training normals, which would turn a
   K-shot method into a (K + 30)-shot one (§3.3). With K = 1 the inter-image similarity is undefined; as in the
   release code (mean of an empty set), no augmentation is then selected.
3. fp16 inference; pixel maps go through the shared harness (bilinear upsampling to native resolution and
   sigma = 4 Gaussian smoothing), as for every baseline.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from ..backbones.dinov2 import DINOv2Extractor, preprocess_square
from .base import Baseline, ScoreOutput, mean_top1p

ALL_ROTATIONS = (0, 45, 90, 135, 180, 225, 270, 315)
ROTATE90 = (0, 90, 180, 270)
LAYERS = (7, 9, 11)            # 0-based block indices = HF hidden_states 8, 10, 12
ROT_TOL, FLIP_TOL = 0.017, 0.003


class DuoAD(Baseline):
    provenance = "re-implementation of official release code (github.com/inventec-ai-center/DuoAD)"

    def __init__(self, variant: str = "vitb14", resolution: int = 448, half: bool = True, device: str = "cuda"):
        self.variant, self.resolution, self.half, self.device = variant, resolution, half, device
        self.name = f"duoad_{variant}"
        self.ext = DINOv2Extractor(variant, layers=(-1,), device=device, half=half)
        self.model = self.ext.model
        self.bank: list[torch.Tensor] | None = None
        self.selected: dict = {}

    def config(self) -> dict:
        return {"method": "DuoAD", "backbone": f"dinov2_{self.variant}", "registers": False,
                "resolution": [self.resolution, self.resolution], "layers_1based": [l + 1 for l in LAYERS],
                "layer_fusion": "score_avg", "similarity_aggregation": "max", "cosine_clamp": [-1, 1],
                "saliency": "last-layer CLS attention, (a - mean + 1).clamp(min=0)", "image_score": "top1 (mean top 1%)",
                "augmentation_mode": "auto (analysis on the K supports)", "rot_tolerance": ROT_TOL,
                "flip_tolerance": FLIP_TOL, "fp16": self.half, "provenance": self.provenance}

    # ------------------------------------------------------------------ backbone
    def _input(self, img: np.ndarray | torch.Tensor) -> torch.Tensor:
        return preprocess_square(img, self.resolution)

    @torch.inference_mode()
    def _forward(self, x: torch.Tensor, want_attn: bool = False):
        """x (B, 3, H, W) -> (feature maps {block: (B, h, w, C)}, normed CLS (B, C), CLS attention (B, h*w) or None)."""
        m = self.model
        x = x.to(self.device, torch.float16 if self.ext.half else torch.float32)
        B, _, H, W = x.shape
        h, w = H // 14, W // 14
        t = m.prepare_tokens_with_masks(x)
        n_pre = 1 + getattr(m, "num_register_tokens", 0)
        feats, attn_row = {}, None
        last = len(m.blocks) - 1
        for i, blk in enumerate(m.blocks):
            if want_attn and i == last:
                a = blk.attn
                y = blk.norm1(t)
                qkv = a.qkv(y).reshape(B, y.shape[1], 3, a.num_heads, -1).permute(2, 0, 3, 1, 4)
                q, k = qkv[0] * a.scale, qkv[1]
                att = (q @ k.transpose(-2, -1)).float().softmax(dim=-1)      # (B, heads, N, N)
                attn_row = att[:, :, 0, n_pre:].mean(dim=1)                  # CLS row, head mean -> (B, h*w)
            t = blk(t)
            if i in LAYERS:
                feats[i] = m.norm(t)[:, n_pre:].reshape(B, h, w, -1).float()
        cls = m.norm(t)[:, 0].float()
        return feats, cls, attn_row

    # ------------------------------------------------------------------ augmentation analysis (support images only)
    @staticmethod
    def _rotate(img: np.ndarray, angle: int) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        return TF.rotate(x, angle=angle, interpolation=TF.InterpolationMode.BILINEAR) if angle else x

    def _cls(self, imgs: list) -> torch.Tensor:
        out = []
        for im in imgs:
            arr = im.permute(1, 2, 0).numpy() if isinstance(im, torch.Tensor) else im
            out.append(self._forward(self._input(arr).unsqueeze(0))[1])
        return F.normalize(torch.cat(out), dim=-1).cpu()

    def _analyze(self, supports: list[np.ndarray]) -> tuple[bool, bool, bool, dict]:
        n = len(supports)
        base = self._cls(supports)
        sim = base @ base.T
        off = ~torch.eye(n, dtype=torch.bool)
        test_mean = float(sim[off].mean()) if n > 1 else float("nan")
        rot = self._cls([self._rotate(s, a) for a in ALL_ROTATIONS for s in supports])       # angle-major order
        rsim = rot @ rot.T
        owner = torch.arange(len(ALL_ROTATIONS) * n) % n
        same = owner[None] == owner[:, None]
        rot_mean = float(rsim[~same].mean()) if (~same).any() else float("nan")
        same90 = same.clone()
        for i, a in enumerate(ALL_ROTATIONS):
            if a % 90:
                same90[n * i:n * (i + 1), :] = True
                same90[:, n * i:n * (i + 1)] = True
        rot90_mean = float(rsim[~same90].mean()) if (~same90).any() else float("nan")
        flip = self._cls([self._rotate(s, 0) for s in supports] + [torch.flip(self._rotate(s, 0), dims=[2]) for s in supports])
        fsim = flip @ flip.T
        fowner = torch.arange(2 * n) % n
        fsame = fowner[None] == fowner[:, None]
        flip_mean = float(fsim[~fsame].mean()) if (~fsame).any() else float("nan")
        can_rot = rot_mean * (1 + ROT_TOL) >= test_mean          # NaN comparisons are False (as in the release code)
        can_rot90 = rot90_mean * (1 + ROT_TOL) >= test_mean
        can_flip = flip_mean * (1 + FLIP_TOL) >= test_mean
        return bool(can_rot), bool(can_rot90), bool(can_flip), {
            "test_mean": test_mean, "rot_mean": rot_mean, "rot90_mean": rot90_mean, "flip_mean": flip_mean}

    # ------------------------------------------------------------------ few-shot model
    def fit(self, supports: list[np.ndarray], category: str, seed: int) -> None:
        can_rot, can_rot90, can_flip, sims = self._analyze(supports)
        angles = ALL_ROTATIONS if can_rot else (ROTATE90 if can_rot90 else (0,))
        self.selected = {"rotation_angles": list(angles), "flip": can_flip, "similarities": sims}
        bank = {l: [] for l in LAYERS}
        for a in angles:
            for s in supports:
                r = self._rotate(s, a)
                variants = [r, torch.flip(r, dims=[2])] if can_flip else [r]
                for v in variants:
                    f, _, _ = self._forward(self._input(v.permute(1, 2, 0).numpy()).unsqueeze(0))
                    for l in LAYERS:
                        bank[l].append(F.normalize(f[l].reshape(-1, f[l].shape[-1]), dim=-1).half())
        self.bank = [torch.cat(bank[l]).to(self.device) for l in LAYERS]

    def prepare_test(self, images: list[np.ndarray], category: str):
        reps = []
        for img in images:
            f, _, attn = self._forward(self._input(img).unsqueeze(0), want_attn=True)
            a = attn[0]
            a = (a - a.min()) / (a.max() - a.min() + 1e-6)
            sal = ((a - a.mean()) + 1.0).clamp(min=0.0)
            grid = f[LAYERS[0]].shape[1:3]
            reps.append(([F.normalize(f[l][0].reshape(-1, f[l].shape[-1]), dim=-1).half().cpu() for l in LAYERS],
                         sal.cpu(), tuple(grid)))
        return reps

    @torch.inference_mode()
    def score(self, test_repr) -> ScoreOutput:
        scores, maps = [], []
        for toks, sal, grid in test_repr:
            layer_maps = []
            for t, mem in zip(toks, self.bank):
                t = t.to(self.device)
                best = torch.empty(t.shape[0], device=self.device)
                for i in range(0, t.shape[0], 1024):
                    best[i:i + 1024] = (t[i:i + 1024] @ mem.T).float().amax(dim=1)
                sim01 = (best.clamp(-1, 1) + 1.0) / 2.0
                layer_maps.append(1.0 - sim01)
            amap = (torch.stack(layer_maps).mean(0) * sal.to(self.device)).cpu().numpy()
            scores.append(mean_top1p(amap))
            maps.append(amap.reshape(grid))
        return ScoreOutput(np.asarray(scores), maps, extra={"selected_augmentation": self.selected})
