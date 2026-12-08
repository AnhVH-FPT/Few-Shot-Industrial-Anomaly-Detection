"""PatchCore (Roth et al., CVPR 2022) re-implemented from the official code
(github.com/amazon-science/patchcore-inspection; Apache-2.0) with its original CNN features.

Faithful to the official default MVTec configuration (sample_training.sh, first line):
WideResNet-50-2 (torchvision IMAGENET1K_V1), layers 2 and 3, 3 x 3 local patch aggregation (unfold, padding 1),
layer-3 patches bilinearly resized to the layer-2 grid, per-layer adaptive average pooling to 1024 dimensions
(MeanMapper) followed by adaptive average pooling of the stacked layers to 1024 dimensions (Aggregator), 1-NN
squared Euclidean patch score (faiss IndexFlatL2 convention), image score = maximum patch score.
Protocol deviations (documented in baseline_availability.json):
* the image is resized to 224 x 224 without the 256 -> 224 center crop, so the anomaly map covers the whole image
  and can be evaluated at native ground-truth resolution;
* no coreset subsampling (sampling ratio 1.0): with K <= 8 supports the memory has at most 6,272 patches, and the
  coreset only trades accuracy for speed on large memory banks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

from ..backbones.dinov2 import IMAGENET_MEAN, IMAGENET_STD
from ..utils.paths import TORCH_HUB
from .base import Baseline, ScoreOutput, nn_min_l2_distance

WRN50_FILE = TORCH_HUB / "checkpoints" / "wide_resnet50_2-95faca4d.pth"


class PatchCore(Baseline):
    provenance = "re-implementation of official code (github.com/amazon-science/patchcore-inspection)"

    def __init__(self, image_size: int = 224, embed_dim: int = 1024, patchsize: int = 3, device: str = "cuda"):
        self.image_size, self.embed_dim, self.patchsize, self.device = image_size, embed_dim, patchsize, device
        self.name = "patchcore_wrn50"
        net = torchvision.models.wide_resnet50_2()
        net.load_state_dict(torch.load(WRN50_FILE, map_location="cpu", weights_only=True))
        self.net = net.eval().to(device)
        self.memory: torch.Tensor | None = None
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def config(self) -> dict:
        return {"method": "PatchCore", "backbone": "wide_resnet50_2 (IMAGENET1K_V1)", "layers": ["layer2", "layer3"],
                "image_size": self.image_size, "resize": "224x224, no center crop", "patchsize": self.patchsize,
                "embed_dim": self.embed_dim, "coreset_ratio": 1.0, "knn": "1-NN squared L2",
                "image_score": "max patch score", "fp16": False, "provenance": self.provenance}

    @torch.inference_mode()
    def _embed(self, img: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        pil = Image.fromarray(img).resize((self.image_size, self.image_size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        x = (x - self.mean) / self.std
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l1 = n.layer1(x)
        l2 = n.layer2(l1)
        l3 = n.layer3(l2)
        pad = (self.patchsize - 1) // 2
        feats, shapes = [], []
        for f in (l2, l3):
            u = F.unfold(f, kernel_size=self.patchsize, padding=pad, stride=1)        # (1, C*p*p, H*W)
            u = u.reshape(1, f.shape[1], self.patchsize, self.patchsize, -1).permute(0, 4, 1, 2, 3)
            feats.append(u)
            shapes.append(f.shape[-2:])
        ref = shapes[0]
        # layer-3 patches -> layer-2 grid (official _embed)
        f3 = feats[1].reshape(1, shapes[1][0], shapes[1][1], *feats[1].shape[2:])
        f3 = f3.permute(0, 3, 4, 5, 1, 2)
        base = f3.shape
        f3 = f3.reshape(-1, *f3.shape[-2:])
        f3 = F.interpolate(f3.unsqueeze(1), size=tuple(ref), mode="bilinear", align_corners=False).squeeze(1)
        f3 = f3.reshape(*base[:-2], ref[0], ref[1]).permute(0, 4, 5, 1, 2, 3)
        f3 = f3.reshape(1, -1, *f3.shape[-3:])
        layers = [feats[0].reshape(-1, *feats[0].shape[-3:]), f3.reshape(-1, *f3.shape[-3:])]
        mapped = [F.adaptive_avg_pool1d(l.reshape(len(l), 1, -1), self.embed_dim).squeeze(1) for l in layers]
        stacked = torch.stack(mapped, dim=1).reshape(len(mapped[0]), 1, -1)
        emb = F.adaptive_avg_pool1d(stacked, self.embed_dim).reshape(len(mapped[0]), -1)
        return emb.float(), (int(ref[0]), int(ref[1]))

    def prepare_test(self, images, category):
        return [(e.cpu(), g) for e, g in (self._embed(im) for im in images)]

    def fit(self, supports, category, seed) -> None:
        self.memory = torch.cat([self._embed(im)[0] for im in supports])

    def score(self, test_repr) -> ScoreOutput:
        scores, maps = [], []
        for emb, grid in test_repr:
            d = nn_min_l2_distance(emb.to(self.device), self.memory) ** 2
            d = d.cpu().numpy().reshape(grid)
            scores.append(float(d.max()))
            maps.append(d)
        return ScoreOutput(np.asarray(scores), maps)


class PatchCoreNative(PatchCore):
    """PatchCore under its native protocol (accepted proposal P2-6, sensitivity row).

    Differences from ``PatchCore`` (both follow the official code):
    * preprocessing: resize to 256 x 256, then center crop 224 x 224 (official ``MVTecDataset`` transforms);
    * memory: approximate greedy coreset with 10% sampling (``ApproximateGreedyCoresetSampler``: random linear
      projection to 128 dimensions, 10 random starting points, iterative farthest-point selection).
    Evaluation at native resolution: the 28 x 28 score grid of the crop is placed at its position inside the
    32 x 32 grid of the full 256 x 256 image; the border outside the crop (16 px per side at 256 px) receives the
    minimum score of the crop, i.e. it is never flagged. The official code evaluates cropped masks instead.
    """

    provenance = "re-implementation of official code (github.com/amazon-science/patchcore-inspection), native protocol"

    def __init__(self, resize: int = 256, crop: int = 224, coreset: float = 0.1, n_starts: int = 10,
                 proj_dim: int = 128, device: str = "cuda"):
        super().__init__(image_size=crop, device=device)
        self.resize, self.crop, self.coreset, self.n_starts, self.proj_dim = resize, crop, coreset, n_starts, proj_dim
        self.name = "patchcore_wrn50_native"

    def config(self) -> dict:
        c = super().config()
        c.update({"resize": f"{self.resize}x{self.resize}, center crop {self.crop}x{self.crop}",
                  "coreset_ratio": self.coreset, "coreset": "approximate greedy (128-d projection, 10 starts)",
                  "out_of_crop_border": "minimum crop score", "provenance": self.provenance})
        return c

    def _crop(self, img: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(img).resize((self.resize, self.resize), Image.BILINEAR)
        o = (self.resize - self.crop) // 2
        return np.asarray(pil)[o:o + self.crop, o:o + self.crop]

    def prepare_test(self, images, category):
        return [(e.cpu(), g) for e, g in (self._embed(self._crop(im)) for im in images)]

    @torch.inference_mode()
    def _coreset(self, feats: torch.Tensor, seed: int) -> torch.Tensor:
        n = int(len(feats) * self.coreset)
        if n <= 0 or self.coreset >= 1:
            return feats
        g = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn(feats.shape[1], self.proj_dim, generator=g).to(feats.device) / feats.shape[1] ** 0.5
        z = feats @ proj
        starts = torch.randperm(len(z), generator=g)[: min(self.n_starts, len(z))].to(z.device)
        dmin = torch.cdist(z, z[starts]).mean(1)
        idx = []
        for _ in range(n):
            i = int(torch.argmax(dmin))
            idx.append(i)
            dmin = torch.minimum(dmin, torch.cdist(z, z[i:i + 1]).squeeze(1))
        return feats[torch.tensor(idx, device=feats.device)]

    def fit(self, supports, category, seed) -> None:
        feats = torch.cat([self._embed(self._crop(im))[0] for im in supports])
        self.memory = self._coreset(feats, seed)

    def score(self, test_repr) -> ScoreOutput:
        out = super().score(test_repr)
        full = self.resize // 8                                  # layer-2 stride 8 -> 32 x 32 grid at 256 px
        off = (self.resize - self.crop) // 16
        maps = []
        for d in out.patch_maps:
            m = np.full((full, full), float(d.min()), np.float32)
            m[off:off + d.shape[0], off:off + d.shape[1]] = d
            maps.append(m)
        return ScoreOutput(out.image_scores, maps)
