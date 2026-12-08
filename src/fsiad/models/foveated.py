"""Foveated inference for the primary system (plan v5, Section 11.4; P3 analysis axis).

All constants are fixed in the plan and are not selected on any data:

1. Coarse pass: the primary system (AnomalyDINO ViT-B/14, agnostic, 448 px) gives the coarse patch grid (hc, wc)
   and the image score.
2. Fine view: the image resized so that its short side is 896 px and cropped (top-left, as the coarse view) to
   exactly twice the coarse pixel size, so the fine token grid is (2 hc, 2 wc). It is cut into 224 x 224-px tiles
   (16 x 16 tokens) on a regular grid; edge tiles are shifted inward and may overlap.
3. Tile selection: the B tiles with the highest maximum coarse patch score over their footprint; ties go to the
   lower tile index (stable sort). B in {0, 2, 4, 8, 16}; B = 0 is the coarse pass.
4. Fine memory: every tile of every support at 896 px, for each rotation of the system's mode (the support image is
   rotated at native resolution, as in the coarse pass). Fine patch score = 1-NN cosine distance.
5. Scale normalization (s - mu) / tau per scale; mu, tau = median and IQR of leave-one-support-out patch scores
   (K >= 2) or of spatial-block scores (K = 1; 2 x 2 blocks of the unrotated support, each block scored against the
   unrotated tokens of the other blocks).
6. Fusion: inside refined tiles max(normalized coarse score bilinearly upsampled to the fine grid, normalized fine
   score); elsewhere the normalized upsampled coarse score. The image score stays the coarse image score.

Implementation details that the plan leaves open (declared here before any test evaluation):
* For categories where the primary system masks test backgrounds, fine tokens whose coarse parent token is masked
  are not refined (they keep the normalized coarse value, i.e. the masked raw score 0 after normalization).
* Normalization references use only unmasked support tokens under the same masking rule.
* Where selected tiles overlap, the fine score of a token is the maximum over the tiles that contain it.
* The image-level normalizer (median and IQR of leave-one-support-out or block image scores, mean of the top 1%)
  is computed here as well; it is the support normalization of the P4 analysis (plan Section 6.3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..backbones.dinov2 import PATCH, _normalize, _pil_to_tensor
from ..baselines.anomalydino import MASKING, ROTATIONS, AnomalyDINO, rotate_image
from ..baselines.base import mean_top1p, nn_min_cosine_distance

FINE_SHORT_SIDE = 896
TILE_PX = 224
TILE_TOK = TILE_PX // PATCH          # 16
BUDGETS = (0, 2, 4, 8, 16)


def tile_origins(n: int, tile: int = TILE_TOK) -> list[int]:
    """Regular tile origins along one axis of n tokens; the last tile is shifted inward."""
    if n <= tile:
        return [0]
    k = int(np.ceil(n / tile))
    return sorted({min(i * tile, n - tile) for i in range(k)})


def tile_grid(hf: int, wf: int) -> list[tuple[int, int]]:
    """Row-major tile origins (y0, x0) in fine-token units; this order defines the tile index."""
    return [(y, x) for y in tile_origins(hf) for x in tile_origins(wf)]


_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def fine_view(img: np.ndarray, coarse_hw_px: tuple[int, int], device: str | None = None) -> torch.Tensor:
    """Normalized (3, 2 Hc, 2 Wc) tensor of the image at short side 896 px, cropped like the coarse view.

    The resize is bicubic with antialiasing, computed on ``device`` (default: CUDA when available) with
    torch.nn.functional.interpolate; the coarse view keeps the PIL pipeline of the primary system. The GPU resize is
    an implementation choice for latency (declared 2026-12-06, before any foveated test evaluation); it does not
    change any constant of plan v5, Section 11.4.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    h, w = img.shape[:2]
    nw, nh = (FINE_SHORT_SIDE, int(FINE_SHORT_SIDE * h / w)) if w <= h else (int(FINE_SHORT_SIDE * w / h), FINE_SHORT_SIDE)
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1)[None].float() / 255.0
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", antialias=True, align_corners=False).clamp_(0.0, 1.0)
    x = (x - _MEAN.to(device)) / _STD.to(device)
    H, W = 2 * coarse_hw_px[0], 2 * coarse_hw_px[1]
    assert x.shape[2] >= H and x.shape[3] >= W, (x.shape, H, W)
    return x[0, :, :H, :W]


def select_tiles(coarse_up: np.ndarray, origins: list[tuple[int, int]], B: int) -> list[int]:
    """Indices of the B tiles with the highest maximum coarse score over their footprint (ties: lower index)."""
    if B <= 0:
        return []
    m = np.array([coarse_up[y:y + TILE_TOK, x:x + TILE_TOK].max() for y, x in origins])
    order = np.argsort(-m, kind="stable")
    return [int(i) for i in order[:min(B, len(origins))]]


def upsample2(grid: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(grid, np.float32))[None, None]
    return F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)[0, 0].numpy()


def fuse(coarse_norm: np.ndarray, fine_norm_tiles: np.ndarray, fine_valid: np.ndarray, origins, selected) -> np.ndarray:
    """coarse_norm (hc, wc); fine_norm_tiles (T, 16, 16); fine_valid (T, 16, 16) bool -> fused (2hc, 2wc) map."""
    out = upsample2(coarse_norm)
    if not selected:
        return out
    fine = np.full(out.shape, -np.inf, np.float32)
    for i in selected:
        y, x = origins[i]
        v = np.where(fine_valid[i], fine_norm_tiles[i], -np.inf)
        fine[y:y + TILE_TOK, x:x + TILE_TOK] = np.maximum(fine[y:y + TILE_TOK, x:x + TILE_TOK], v)
    return np.maximum(out, fine)


def robust(values: np.ndarray) -> tuple[float, float]:
    q25, med, q75 = np.percentile(np.asarray(values, np.float64), [25, 50, 75])
    return float(med), float(max(q75 - q25, 1e-8))


@dataclass
class Normalizers:
    coarse: tuple[float, float]          # patch level, coarse scale (also the pixel-map normalizer of P4)
    fine: tuple[float, float]            # patch level, fine scale
    image: tuple[float, float]           # image level (P4 support-normalized image score)
    n_reference_units: int               # K (leave-one-out) or 4 (spatial blocks, K = 1)


class FoveatedPrimary:
    """Coarse primary system + fine tile memory + normalizers; also hosts the 672-px single-pass control."""

    def __init__(self, dataset: str = "mvtec_ad", half: bool = True, device: str = "cuda", with_672: bool = True):
        self.coarse = AnomalyDINO("vitb14", "agnostic", 448, dataset, half=half, device=device)
        self.ext, self.device = self.coarse.ext, device
        self.single672 = AnomalyDINO("vitb14", "agnostic", 672, dataset, half=half, device=device,
                                     extractor=self.ext) if with_672 else None
        self.dataset = dataset

    def set_dataset(self, ds: str) -> None:
        self.dataset = self.coarse.dataset = ds
        if self.single672 is not None:
            self.single672.dataset = ds

    def config(self) -> dict:
        return {"system": "foveated anomalydino_vitb14_agnostic (plan v5, Section 11.4)", "coarse_resolution": 448,
                "fine_short_side": FINE_SHORT_SIDE, "tile_px": TILE_PX, "budgets": list(BUDGETS),
                "rotations": list(ROTATIONS), "normalization": "median/IQR of leave-one-support-out (K>=2) or 2x2 "
                "spatial-block (K=1) patch scores per scale", "fusion": "max inside refined tiles",
                "control": "single 672-px pass of the primary system" if self.single672 else None}

    # ------------------------------------------------------------------ features
    def masked(self, category: str) -> bool:
        return MASKING[self.dataset].get(category, False)

    @torch.inference_mode()
    def coarse_tokens(self, img: np.ndarray, category: str, use_mask: bool | None = None):
        """-> (L2-normalized tokens (P, C) fp16 on device, grid (hc, wc), mask (P,) bool)."""
        t, grid = self.coarse._tokens(img)
        use = self.masked(category) if use_mask is None else use_mask
        mask = self.coarse.mask(t, grid) if use else np.ones(t.shape[0], bool)
        return F.normalize(t, dim=-1).to(torch.float16), grid, mask

    @torch.inference_mode()
    def fine_tiles(self, img: np.ndarray, grid: tuple[int, int], tiles: list[int] | None = None, batch: int = 16):
        """-> (tokens (T, 16, 16, C) fp16 on device, origins). ``tiles`` restricts extraction to those indices."""
        hc, wc = grid
        x = fine_view(img, (hc * PATCH, wc * PATCH))
        origins = tile_grid(2 * hc, 2 * wc)
        idx = list(range(len(origins))) if tiles is None else list(tiles)
        crops = [x[:, PATCH * y:PATCH * y + TILE_PX, PATCH * xx:PATCH * xx + TILE_PX] for y, xx in (origins[i] for i in idx)]
        out = []
        for s in range(0, len(crops), batch):
            f = self.ext(torch.stack(crops[s:s + batch]), layers=(-1,), norm=True)[-1]
            out.append(F.normalize(f, dim=-1).to(torch.float16))
        tok = torch.cat(out) if out else torch.empty(0, TILE_TOK, TILE_TOK, 768, device=self.device, dtype=torch.float16)
        return tok, origins

    @staticmethod
    def fine_valid(mask: np.ndarray, grid: tuple[int, int], origins) -> np.ndarray:
        m2 = np.kron(mask.reshape(grid), np.ones((2, 2), bool)).astype(bool)
        return np.stack([m2[y:y + TILE_TOK, x:x + TILE_TOK] for y, x in origins])

    # ------------------------------------------------------------------ fit
    @torch.inference_mode()
    def fit(self, supports: list[np.ndarray], category: str) -> Normalizers:
        K = len(supports)
        coarse_rot, fine_rot, unrot = [], [], []
        for img in supports:
            cr, fr = [], []
            for ang in ROTATIONS:
                im = rotate_image(img, ang) if ang else img
                tok, grid, mask = self.coarse_tokens(im, category, use_mask=False)
                ft, origins = self.fine_tiles(im, grid)
                cr.append(tok)
                fr.append(ft.reshape(-1, ft.shape[-1]))
                if ang == 0:
                    _, _, m = self.coarse_tokens(img, category)
                    unrot.append({"coarse": tok, "grid": grid, "mask": m, "fine": ft, "origins": origins,
                                  "fvalid": self.fine_valid(m, grid, origins)})
            coarse_rot.append(torch.cat(cr))
            fine_rot.append(torch.cat(fr))
        self.coarse.memory = torch.cat(coarse_rot)
        self.fine_memory = torch.cat(fine_rot)
        if self.single672 is not None:
            self.single672.fit(supports, category, 0)
        self.norm = self._normalizers(coarse_rot, fine_rot, unrot)
        return self.norm

    def _normalizers(self, coarse_rot, fine_rot, unrot) -> Normalizers:
        K = len(unrot)
        pc, pf, im = [], [], []
        if K >= 2:
            for j in range(K):
                cmem = torch.cat([coarse_rot[i] for i in range(K) if i != j])
                fmem = torch.cat([fine_rot[i] for i in range(K) if i != j])
                u = unrot[j]
                d = nn_min_cosine_distance(u["coarse"], cmem).cpu().numpy()
                d[~u["mask"]] = 0.0
                pc.append(d[u["mask"]])
                im.append(mean_top1p(d))
                ft = u["fine"].reshape(-1, u["fine"].shape[-1])
                fv = u["fvalid"].reshape(-1)
                if fv.any():
                    pf.append(nn_min_cosine_distance(ft[torch.from_numpy(fv).to(ft.device)], fmem).cpu().numpy())
            n_units = K
        else:
            u = unrot[0]
            hc, wc = u["grid"]
            yy, xx = np.divmod(np.arange(hc * wc), wc)
            cblock = (yy >= hc // 2).astype(int) * 2 + (xx >= wc // 2).astype(int)
            fy, fx, fidx = [], [], []
            for t, (oy, ox) in enumerate(u["origins"]):
                gy, gx = np.mgrid[oy:oy + TILE_TOK, ox:ox + TILE_TOK]
                fy.append(gy.ravel()); fx.append(gx.ravel())
            fy, fx = np.concatenate(fy), np.concatenate(fx)
            fblock = (fy >= hc).astype(int) * 2 + (fx >= wc).astype(int)
            ftok = u["fine"].reshape(-1, u["fine"].shape[-1])
            fv = u["fvalid"].reshape(-1)
            for b in range(4):
                inb = cblock == b
                if inb.any() and (~inb).any():
                    sel = torch.from_numpy(inb).to(u["coarse"].device)
                    d = nn_min_cosine_distance(u["coarse"][sel], u["coarse"][~sel]).cpu().numpy()
                    m = u["mask"][inb]
                    d[~m] = 0.0
                    pc.append(d[m])
                    im.append(mean_top1p(d))
                finb = fblock == b
                q = finb & fv
                if q.any() and (~finb).any():
                    pf.append(nn_min_cosine_distance(ftok[torch.from_numpy(q).to(ftok.device)],
                                                     ftok[torch.from_numpy(~finb).to(ftok.device)]).cpu().numpy())
            n_units = 4
        cat = lambda xs: np.concatenate([x for x in xs if len(x)]) if any(len(x) for x in xs) else np.array([0.0, 1.0])  # noqa: E731
        return Normalizers(robust(cat(pc)), robust(cat(pf)), robust(np.asarray(im)), n_units)

    # ------------------------------------------------------------------ scoring
    @torch.inference_mode()
    def coarse_scores(self, tok: torch.Tensor, mask: np.ndarray) -> np.ndarray:
        d = np.zeros(tok.shape[0], np.float32)
        if mask.any():
            sel = torch.from_numpy(mask).to(tok.device)
            d[mask] = nn_min_cosine_distance(tok[sel].to(self.device), self.coarse.memory).cpu().numpy()
        return d

    @torch.inference_mode()
    def fine_scores(self, ftok: torch.Tensor, fvalid: np.ndarray) -> np.ndarray:
        """ftok (T, 16, 16, C), fvalid (T, 16, 16) -> raw fine distances (T, 16, 16); invalid tokens = 0."""
        out = np.zeros(fvalid.shape, np.float32)
        v = fvalid.reshape(-1)
        if v.any():
            q = ftok.reshape(-1, ftok.shape[-1])[torch.from_numpy(v).to(ftok.device)].to(self.device)
            out.reshape(-1)[v] = nn_min_cosine_distance(q, self.fine_memory).cpu().numpy()
        return out

    def foveated_map(self, d_coarse: np.ndarray, grid, d_fine: np.ndarray, fvalid: np.ndarray, origins, B: int):
        """Normalized fused map on the fine grid for budget B (B = 0: normalized coarse map on the coarse grid)."""
        (mc, tc), (mf, tf) = self.norm.coarse, self.norm.fine
        cn = (d_coarse.reshape(grid) - mc) / tc
        if B == 0:
            return cn, []
        sel = select_tiles(upsample2(d_coarse.reshape(grid)), origins, B)
        return fuse(cn, (d_fine - mf) / tf, fvalid, origins, sel), sel

    @torch.inference_mode()
    def infer(self, img: np.ndarray, category: str, B: int) -> tuple[float, np.ndarray]:
        """End-to-end inference of one image (used for latency): coarse pass, tile selection, fine pass on B tiles."""
        tok, grid, mask = self.coarse_tokens(img, category)
        d = self.coarse_scores(tok, mask)
        score = mean_top1p(d)
        if B == 0:
            return score, (d.reshape(grid) - self.norm.coarse[0]) / self.norm.coarse[1]
        origins = tile_grid(2 * grid[0], 2 * grid[1])
        sel = select_tiles(upsample2(d.reshape(grid)), origins, B)
        ft, _ = self.fine_tiles(img, grid, sel)
        fv_all = self.fine_valid(mask, grid, origins)
        df = np.zeros(fv_all.shape, np.float32)
        df[sel] = self.fine_scores(ft, fv_all[sel])
        cn = (d.reshape(grid) - self.norm.coarse[0]) / self.norm.coarse[1]
        return score, fuse(cn, (df - self.norm.fine[0]) / self.norm.fine[1], fv_all, origins, sel)
