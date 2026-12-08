"""DPLM-AD (Liu and Xu, arXiv 2611.35541, 2026): training-free few-shot anomaly detection with position-debiased
piecewise-linear manifolds. Re-implementation from the paper text (no public code was found); plan v4 Section 10.1
(accepted proposal P3-pre-1). Backbone-matched to our comparison: DINOv2 ViT-B/14 at 448 x 448.

Stages, as described in the paper:
1. Positional subspace: 12 semantic-free probe images (3 uniform gray levels, 4 linear gradients, 2 radial
   gradients, 3 heavily smoothed low-amplitude noise fields with fixed seeds) pass through the same feature map;
   probe patch features are centered and decomposed by SVD; B = top-s right singular vectors; features are
   expressed in the orthogonal complement, x_hat = B_perp^T x (dimension D - s).
2. Local affine subspaces: spherical k-means++ (M clusters) on unit-normalized x_hat of the reference patches; per
   cluster mean and covariance of the *unnormalized* x_hat, OAS shrinkage with gamma clipped to [0.01, 0.95]; rank
   r_m = min(r_tau, r_max, max(1, n_m - 2)) with tau = 0.95, r_max = 192; minimum cluster size 5.
3. Patch score: candidate clusters H_p = {m : cos(x_hat_p, c_m) > 0} plus the arg-max cluster; s0 = min over H_p of
   the squared residual of x_hat_p - mu_m after projection onto the cluster basis.
4. Graph diffusion on the raw (unprojected, L2-normalized) test features over a 5 x 5 neighbourhood with replicate
   padding: W_pq = exp((<f_p, f_q> - 1) / tau_g), tau_g = 0.1; s^(t+1) = (1 - eta) s0 + eta D^-1 W s^(t), eta = 0.5,
   T = 3.
5. Image score: mean of the top 1% of the bilinearly upsampled map.
6. Reference augmentation: 30 rotations per support for orientation-invariant classes, disabled for transistor.

Choices for details the paper does not state (labeled deviations, fixed before any run):
* Blocks: the paper uses blocks 13-19 of the 24-block DINOv3-L/16 (about the middle 55-80% of depth). For the
  12-block ViT-B/14 we use 0-based blocks 6-9 (the same relative depth), averaged as raw hidden states (Eq. 1).
* s = 32 (paper default) for D = 768.
* Probe construction: 448 x 448 RGB gray images; uniform levels 64, 128, 192; linear gradients 0-255 left-right,
  top-bottom and the two diagonals; radial gradients centered, bright-center and dark-center; three Gaussian-noise
  fields (seeds 0, 1, 2) smoothed with a 32-pixel Gaussian and scaled to +-20 gray levels around 128. ImageNet
  normalization as for real images.
* Rotation augmentation: the same RandomRotation(0, 345) x 30 protocol as our SubspaceAD baseline (the paper states
  that identical augmentations were used across methods); "orientation-invariant classes" = every category except
  transistor, as in SubspaceAD.
* k-means: 50 Lloyd iterations, k-means++ seeding with the run seed; clusters smaller than 5 are merged into the
  nearest remaining centroid.
* The 5 x 5 neighbourhood includes the centre patch; no Gaussian smoothing is applied before the image score.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from ..backbones.dinov2 import DINOv2Extractor, preprocess_square
from .base import Baseline, ScoreOutput, mean_top1p

BLOCKS = {"vitb14": (6, 7, 8, 9), "vits14": (6, 7, 8, 9), "vitl14": (12, 13, 14, 15, 16, 17, 18)}
NO_AUG = ("transistor",)


def probe_images(size: int = 448) -> list[np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1)
    rr = np.hypot(xx - 0.5, yy - 0.5) / np.hypot(0.5, 0.5)
    fields = [np.full((size, size), v, np.float32) for v in (64, 128, 192)]
    fields += [255 * xx, 255 * yy, 255 * (xx + yy) / 2, 255 * (xx + (1 - yy)) / 2]
    fields += [255 * (1 - rr), 255 * rr]
    for s in (0, 1, 2):
        n = cv2.GaussianBlur(np.random.default_rng(s).normal(size=(size, size)).astype(np.float32), (0, 0), 32)
        fields.append(128 + 20 * n / (np.abs(n).max() + 1e-8))
    return [np.repeat(np.clip(f, 0, 255).astype(np.uint8)[..., None], 3, 2) for f in fields]


def spherical_kmeans(X: torch.Tensor, M: int, seed: int, iters: int = 50, n_min: int = 5) -> torch.Tensor:
    """X: (n, d) unit rows -> labels (n,). k-means++ seeding, cosine assignment."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = X.shape[0]
    idx = [int(torch.randint(n, (1,), generator=g))]
    dmin = 1 - X @ X[idx[0]]
    for _ in range(1, M):
        p = dmin.clamp_min(0).double().cpu()
        p = p / p.sum() if p.sum() > 0 else torch.full_like(p, 1.0 / n)
        idx.append(int(torch.multinomial(p, 1, generator=g)))
        dmin = torch.minimum(dmin, 1 - X @ X[idx[-1]])
    C = X[idx].clone()
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        for m in range(C.shape[0]):
            sel = lab == m
            if sel.any():
                C[m] = F.normalize(X[sel].mean(0), dim=0)
    lab = (X @ C.T).argmax(1)
    while True:                                   # merge undersized clusters into the nearest remaining centroid
        cnt = torch.bincount(lab, minlength=C.shape[0])
        small = [m for m in range(C.shape[0]) if 0 < cnt[m] < n_min]
        keep = [m for m in range(C.shape[0]) if cnt[m] >= n_min]
        if not small or not keep:
            break
        Ck = C[keep]
        for m in small:
            sel = lab == m
            lab[sel] = torch.as_tensor(keep, device=X.device)[(X[sel] @ Ck.T).argmax(1)]
    _, lab = torch.unique(lab, return_inverse=True)
    return lab


def oas(S: torch.Tensor, n: int) -> torch.Tensor:
    d = S.shape[0]
    tr, tr2 = torch.trace(S), torch.trace(S @ S)
    num = (1 - 2 / d) * tr2 + tr ** 2
    den = (n + 1 - 2 / d) * (tr2 - tr ** 2 / d)
    g = float((num / den).clamp(0.01, 0.95)) if den > 0 else 0.95
    return (1 - g) * S + g * tr / d * torch.eye(d, dtype=S.dtype, device=S.device)


class DPLMAD(Baseline):
    provenance = "re-implementation from the paper (arXiv 2611.35541); no public code found"

    def __init__(self, variant: str = "vitb14", resolution: int = 448, s: int = 32, M: int = 12, tau: float = 0.95,
                 r_max: int = 192, aug_count: int = 30, half: bool = True, device: str = "cuda",
                 extractor: DINOv2Extractor | None = None):
        self.variant, self.resolution, self.s, self.M, self.tau, self.r_max = variant, resolution, s, M, tau, r_max
        self.aug_count, self.half, self.device = aug_count, half, device
        self.blocks = BLOCKS[variant]
        self.name = f"dplmad_{variant}"
        self.ext = extractor or DINOv2Extractor(variant, layers=self.blocks, device=device, half=half)
        P = torch.cat([self._raw(p) for p in probe_images(resolution)])
        P = P - P.mean(0)
        _, _, Vt = torch.linalg.svd(P, full_matrices=False)
        self.B_perp = Vt[s:].T.contiguous()                         # (D, D - s)
        self.clusters = None

    def config(self) -> dict:
        return {"method": "DPLM-AD", "backbone": f"dinov2_{self.variant}", "resolution": self.resolution,
                "blocks_0based": list(self.blocks), "positional_rank_s": self.s, "M": self.M, "tau": self.tau,
                "r_max": self.r_max, "oas_clip": [0.01, 0.95], "diffusion": {"w_g": 5, "tau_g": 0.1, "eta": 0.5, "T": 3},
                "aug_count": self.aug_count, "no_aug_categories": list(NO_AUG), "image_score": "mean top 1% of map",
                "fp16": self.half, "provenance": self.provenance}

    def _raw(self, img) -> torch.Tensor:
        x = preprocess_square(img, self.resolution)
        f = self.ext(x, layers=self.blocks, norm=False)
        t = torch.stack([f[b][0] for b in self.blocks]).mean(0)
        self._grid = (t.shape[0], t.shape[1])
        return t.reshape(-1, t.shape[-1]).float()

    def prepare_test(self, images, category):
        return [(self._raw(img).cpu(), self._grid) for img in images]

    def fit(self, supports, category, seed) -> None:
        torch.manual_seed(seed)
        aug = T.RandomRotation(degrees=(0, 345)) if (self.aug_count > 0 and category not in NO_AUG) else None
        feats = []
        for img in supports:
            pil = Image.fromarray(img)
            for p in [pil] + ([aug(pil) for _ in range(self.aug_count)] if aug else []):
                feats.append(self._raw(np.asarray(p)) @ self.B_perp)
        X = torch.cat(feats).double()
        lab = spherical_kmeans(F.normalize(X.float(), dim=-1), self.M, seed)
        self.clusters = []
        for m in range(int(lab.max()) + 1):
            Xm = X[lab == m]
            n = Xm.shape[0]
            mu = Xm.mean(0)
            S = (Xm - mu).T @ (Xm - mu) / max(n - 1, 1)
            ev, evec = torch.linalg.eigh(oas(S, n))
            ev, evec = ev.flip(0), evec.flip(1)
            r_tau = int(torch.searchsorted(torch.cumsum(ev, 0) / ev.sum(),
                                           torch.tensor([self.tau], dtype=ev.dtype, device=ev.device)).item()) + 1
            r = min(r_tau, self.r_max, max(1, n - 2))
            self.clusters.append((mu, evec[:, :r].contiguous(), F.normalize(mu.float(), dim=0)))

    def _diffuse(self, s0: torch.Tensor, raw: torch.Tensor, grid) -> torch.Tensor:
        h, w = grid
        f = F.normalize(raw, dim=-1).T.reshape(1, -1, h, w)
        fp = F.pad(f, (2, 2, 2, 2), mode="replicate")
        nb = F.unfold(fp, 5).view(f.shape[1], 25, h * w)                       # (C, 25, P)
        Wt = torch.exp(((f.reshape(f.shape[1], 1, h * w) * nb).sum(0) - 1) / 0.1)   # (25, P)
        Pw = Wt / Wt.sum(0, keepdim=True)
        s = s0.clone()
        for _ in range(3):
            sp = F.unfold(F.pad(s.view(1, 1, h, w), (2, 2, 2, 2), mode="replicate"), 5).view(25, h * w)
            s = 0.5 * s0 + 0.5 * (Pw * sp).sum(0)
        return s

    def score(self, test_repr) -> ScoreOutput:
        scores, maps = [], []
        cent = torch.stack([c[2] for c in self.clusters])
        for raw, grid in test_repr:
            raw = raw.to(self.device)
            xh = (raw @ self.B_perp).double()
            a = F.normalize(xh.float(), dim=-1) @ cent.T                             # (P, M)
            cand = (a > 0) | (torch.arange(len(self.clusters), device=a.device)[None] == a.argmax(1, keepdim=True))
            res = torch.full(a.shape, float("inf"), dtype=torch.float64, device=a.device)
            for m, (mu, Cb, _) in enumerate(self.clusters):
                v = xh - mu
                res[:, m] = (v ** 2).sum(1) - ((v @ Cb) ** 2).sum(1)
            s0 = res.masked_fill(~cand, float("inf")).min(1).values.clamp_min(0).float()
            s = self._diffuse(s0, raw, grid).cpu().numpy().reshape(grid)
            up = cv2.resize(s, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
            scores.append(mean_top1p(up))
            maps.append(s)
        return ScoreOutput(np.asarray(scores), maps, extra={"n_clusters": len(self.clusters)})
