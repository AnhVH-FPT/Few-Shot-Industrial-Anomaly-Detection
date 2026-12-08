"""Pre-Phase-3 feasibility probe for the P2 alignment pipeline (not a result; no test data).

Purpose: before the Phase 3 modules are written, check on development data only that
(a) C8 search + mutual-NN correspondences + RANSAC similarity estimation on frozen DINOv2 tokens recovers a known
    synthetic rigid motion, and
(b) the extra latency and peak VRAM of the alignment stages fit the deployment budget of the reference GPU.

Data: the K = 1 support image and val_normal images of a few pose-sensitive development categories of MVTec AD and
VisA (seed 42). A val_normal image is rotated by a known angle and translated by a known offset; the probe estimates
the motion relative to the support-derived pipeline input and reports the angular/translation error. MPDD is
held out and never read. The locked test splits are never read.

This is a simplified prototype: no instance separation, single layer (last block), ViT-B/14 at 448 px.
Every number it prints is a development-data feasibility measurement, to be labeled as such.

Usage: python scripts/experiments/align_feasibility_probe.py
"""
from __future__ import annotations

import time

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from fsiad.backbones.dinov2 import DINOv2Extractor, preprocess_square
from fsiad.data.splits import load_split
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.paths import PROJECT_ROOT, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything

OUT = RESULTS / "align_feasibility_probe.json"
CATS = {"mvtec_ad": ["screw", "metal_nut", "hazelnut", "transistor"], "visa": ["macaroni2", "capsules", "pcb1"]}
SIZE, PATCH, N_VAL, SEED = 448, 14, 4, 42
ANGLES = (0.0, 20.0, 45.0, 100.0, 170.0)
SHIFT_FRAC = 0.06


def rigid(img: np.ndarray, angle: float, tx: float, ty: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += (tx, ty)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def load(path: str) -> np.ndarray:
    return np.array(Image.open(PROJECT_ROOT / path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))


def feats(ext, imgs: list[np.ndarray]) -> torch.Tensor:
    x = torch.stack([preprocess_square(i, SIZE) for i in imgs])
    return F.normalize(ext(x, layers=(-1,))[-1], dim=-1)          # (B, g, g, C)


def mutual_nn(a: torch.Tensor, b: torch.Tensor):
    """a: (Na, C), b: (Nb, C) unit vectors -> index pairs (ia, ib) of mutual nearest neighbours."""
    s = a @ b.T
    ab, ba = s.argmax(1), s.argmax(0)
    ia = torch.arange(a.shape[0], device=a.device)
    keep = ba[ab] == ia
    return ia[keep], ab[keep]


def align(test_f: torch.Tensor, sup_rot: torch.Tensor):
    """test_f: (g, g, C); sup_rot: (8, g, g, C) support features of the support image rotated by r*45 deg.
    Returns best rotation index, similarity matrix (support grid -> test grid) and inlier count."""
    g = test_f.shape[0]
    yy, xx = np.mgrid[0:g, 0:g]
    coords = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)
    t = test_f.reshape(-1, test_f.shape[-1])
    best = (-1, None, -1)
    for r in range(sup_rot.shape[0]):
        it, isup = mutual_nn(t, sup_rot[r].reshape(-1, t.shape[1]))
        if len(it) < 6:
            continue
        M, inl = cv2.estimateAffinePartial2D(coords[isup.cpu().numpy()], coords[it.cpu().numpy()],
                                             method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=2000,
                                             confidence=0.995)
        n = int(inl.sum()) if inl is not None else 0
        if M is not None and n > best[2]:
            best = (r, M, n)
    return best


def warp_grid(sup_f: torch.Tensor, M: np.ndarray) -> torch.Tensor:
    """Warp support feature grid (g, g, C) into the test frame with similarity M (support -> test, grid units)."""
    g = sup_f.shape[0]
    A = np.vstack([M, [0, 0, 1]])
    inv = np.linalg.inv(A)                                         # test -> support
    # normalized coordinates in [-1, 1] (align_corners=True)
    S = np.array([[2 / (g - 1), 0, -1], [0, 2 / (g - 1), -1], [0, 0, 1]])
    theta = torch.tensor((S @ inv @ np.linalg.inv(S))[:2], dtype=torch.float32, device=sup_f.device)
    grid = F.affine_grid(theta[None], (1, sup_f.shape[-1], g, g), align_corners=True)
    out = F.grid_sample(sup_f.permute(2, 0, 1)[None].float(), grid, mode="bilinear", padding_mode="zeros",
                        align_corners=True)[0].permute(1, 2, 0)
    return F.normalize(out, dim=-1)


def local_window_score(test_f: torch.Tensor, warped: torch.Tensor, w: int = 3) -> torch.Tensor:
    """Position-aware score: min cosine distance to warped support tokens inside a (2w+1)^2 window."""
    g, C = test_f.shape[0], test_f.shape[-1]
    pad = F.pad(warped.permute(2, 0, 1)[None], (w, w, w, w))
    patches = F.unfold(pad, 2 * w + 1).view(C, (2 * w + 1) ** 2, g * g)
    sim = torch.einsum("cn,ckn->kn", test_f.reshape(-1, C).T, patches)
    return 1 - sim.max(0).values.view(g, g)


def sync():
    torch.cuda.synchronize()


def main() -> None:
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    ext = DINOv2Extractor("vitb14", layers=(-1,), device="cuda", half=True)
    rows, times = [], {"backbone_ms": [], "align_ms": [], "warp_score_ms": [], "global_nn_ms": []}
    torch.cuda.reset_peak_memory_stats()
    for ds, cats in CATS.items():
        split = load_split(ds, 1, SEED)["categories"]
        for cat in cats:
            sup_img = load(split[cat]["support"][0])
            sup_rot = feats(ext, [rigid(sup_img, 45.0 * r, 0, 0) for r in range(8)])   # offline per support
            for vpath in split[cat]["val_normal"][:N_VAL]:
                base = load(vpath)
                for ang in ANGLES:
                    tx, ty = rng.uniform(-1, 1, 2) * SHIFT_FRAC * SIZE
                    img = rigid(base, ang, tx, ty)
                    sync(); t0 = time.perf_counter()
                    tf = feats(ext, [img])[0]
                    sync(); t1 = time.perf_counter()
                    r, M, n = align(tf, sup_rot)
                    sync(); t2 = time.perf_counter()
                    if M is not None:
                        s_pos = local_window_score(tf, warp_grid(sup_rot[r], M))
                    sync(); t3 = time.perf_counter()
                    s_glob = 1 - (tf.reshape(-1, tf.shape[-1]) @ sup_rot[0].reshape(-1, tf.shape[-1]).T).max(1).values
                    sync(); t4 = time.perf_counter()
                    times["backbone_ms"].append(1e3 * (t1 - t0)); times["align_ms"].append(1e3 * (t2 - t1))
                    times["warp_score_ms"].append(1e3 * (t3 - t2)); times["global_nn_ms"].append(1e3 * (t4 - t3))
                    est = None
                    if M is not None:
                        est = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                        # total rotation from support frame: C8 pre-rotation + residual; image angle is CCW positive
                        est_total = (45.0 * r - est) % 360.0
                    rows.append({"dataset": ds, "category": cat, "val_image": vpath, "applied_angle_deg": ang,
                                 "applied_shift_px": [float(tx), float(ty)], "c8_index": r, "inliers": n,
                                 "residual_angle_deg": est,
                                 "est_total_angle_deg": None if M is None else est_total,
                                 "mean_score_pos_aware": None if M is None else float(s_pos.mean()),
                                 "mean_score_global_nn": float(s_glob.mean())})
            print(f"{ds}/{cat} done", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    # angular error relative to angle 0 for the same val image (support and val images differ in pose already)
    by_img = {}
    for x in rows:
        by_img.setdefault(x["val_image"], {})[x["applied_angle_deg"]] = x
    errs = []
    for d in by_img.values():
        if 0.0 not in d or d[0.0]["est_total_angle_deg"] is None:
            continue
        ref = d[0.0]["est_total_angle_deg"]
        for a, x in d.items():
            if a == 0.0 or x["est_total_angle_deg"] is None:
                continue
            diff = (x["est_total_angle_deg"] - ref - a + 180.0) % 360.0 - 180.0
            errs.append(abs(diff))
    errs = np.array(errs)
    summary = {k: {"p50": float(np.percentile(v[N_VAL:], 50)), "p95": float(np.percentile(v[N_VAL:], 95))}
               for k, v in times.items()}
    res = {"label": "FEASIBILITY PROBE on development data (val_normal), not a result of the proposed method",
           "config": {"backbone": "dinov2_vitb14", "size": SIZE, "layer": "last", "fp16": True, "seed": SEED,
                      "categories": CATS, "n_val_per_category": N_VAL, "angles": ANGLES, "shift_frac": SHIFT_FRAC,
                      "ransac_threshold_patches": 1.5, "window": 3},
           "angle_recovery_abs_error_deg": {"n": int(len(errs)), "median": float(np.median(errs)),
                                            "p90": float(np.percentile(errs, 90)),
                                            "frac_below_10deg": float((errs < 10).mean())},
           "latency_ms": summary, "peak_vram_gb": peak, "rows": rows,
           "environment": environment_fingerprint(),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    print({k: v for k, v in res.items() if k not in ("rows", "environment")})


if __name__ == "__main__":
    main()
