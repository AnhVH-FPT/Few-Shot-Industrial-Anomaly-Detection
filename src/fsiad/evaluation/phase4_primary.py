"""Final-evaluation entry point for the Phase 4 analyses of the primary system (plan v5, Sections 11.4-11.5).

One pass over the locked test set of every category, for every (K, seed) of the fixed splits, computes:

* **P3 / H2'** - the foveated system at B in {0, 2, 4, 8, 16} and the 672-px single-pass control: the full metric
  bundle of ``evaluate_category`` (including the size-stratified pixel metrics) for each.
* **P4 / H3'** - per test image: the raw image score and label; the support normalizers (image level and pixel
  level); the upper tail of every normal test image's raw pixel map (value at pixel fractions TAIL_FRACS), so that
  false-alarm areas at thresholds fixed later on other data can be read off without storing maps; the same for the
  category's val_normal images (protocol-level calibration pool, used only as a *source* of thresholds).
* **Corruption robustness (descriptive, Step 4.4)** - the primary system on three corrupted copies of the test set
  at K in CORR_SHOTS (declared before evaluation): Gaussian blur, reduced illumination and a small camera shift.

Nothing computed here selects or tunes anything: every constant is fixed in plan v5 or in this module.

Outputs (atomic, one file per (dataset, K, seed, category)) under outputs/results/phase4/{foveation,p4_scores,corruption}/.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from ..baselines.base import mean_top1p
from ..data.datasets import ValNormalSet
from ..data.splits import load_split
from ..metrics.evaluate import evaluate_category, patch_map_to_pixels
from ..models.foveated import BUDGETS, FoveatedPrimary
from ..utils.atomic_io import atomic_write_json
from ..utils.checkpoint import ResumableState
from ..utils.paths import CHECKPOINTS, RESULTS
from ..utils.seeding import environment_fingerprint, seed_everything
from .baseline_runner import load_rgb, load_test_category

PHASE4 = RESULTS / "phase4"
TAIL_FRACS = np.geomspace(1e-5, 0.3, 96)
CORR_SHOTS = (1, 8)


# ------------------------------------------------------------------ corruptions (declared before evaluation)
def corrupt(img: np.ndarray, mask: np.ndarray | None, kind: str) -> tuple[np.ndarray, np.ndarray | None]:
    """blur: Gaussian, sigma = 1.5 px at the 448-px scale; dark: intensities x 0.6; shift: rotation 3 deg about the
    center plus translation by 3% of width and height (image BORDER_REFLECT_101, mask nearest with zero border)."""
    h, w = img.shape[:2]
    if kind == "blur":
        s = 1.5 * min(h, w) / 448.0
        return cv2.GaussianBlur(img, (0, 0), sigmaX=s, sigmaY=s), mask
    if kind == "dark":
        return np.clip(img.astype(np.float32) * 0.6, 0, 255).astype(np.uint8), mask
    if kind == "shift":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)
        M[:, 2] += (0.03 * w, 0.03 * h)
        im = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mk = None if mask is None else cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return im, mk
    raise ValueError(kind)


CORRUPTIONS = ("blur", "dark", "shift")


@torch.inference_mode()
def tail_curve(pixel_map: np.ndarray) -> list[float]:
    """Values v_f such that a fraction f of the map's pixels score above v_f, for f in TAIL_FRACS."""
    t = torch.from_numpy(np.ascontiguousarray(pixel_map, np.float32)).flatten()
    t = t.cuda() if torch.cuda.is_available() else t
    s = torch.sort(t, descending=True).values
    idx = np.minimum((TAIL_FRACS * s.numel()).astype(np.int64), s.numel() - 1)
    return [round(float(v), 6) for v in s[torch.from_numpy(idx).to(s.device)].cpu().numpy()]


def _out(kind: str, ds: str, k: int, seed: int, cat: str):
    return PHASE4 / kind / ds / f"k{k}" / f"seed{seed}" / f"{cat}.json"


def _metrics(test, scores, maps_grid):
    maps = [patch_map_to_pixels(m, msk.shape) for m, msk in zip(maps_grid, test["masks"])]
    return evaluate_category(test["labels"], scores, test["masks"], maps, test["defect_types"]), maps


def prepare_category(fov: FoveatedPrimary, test: dict, ds: str, cat: str, corr: bool) -> dict:
    rep = {"coarse": [], "fine": [], "fvalid": [], "origins": [], "r672": [], "corr": {}}
    for img in test["images"]:
        tok, grid, mask = fov.coarse_tokens(img, cat)
        ft, origins = fov.fine_tiles(img, grid)
        rep["coarse"].append((tok.cpu(), grid, mask))
        rep["fine"].append(ft.cpu())
        rep["fvalid"].append(fov.fine_valid(mask, grid, origins))
        rep["origins"].append(origins)
    rep["r672"] = fov.single672.prepare_test(test["images"], cat)
    if corr:
        for kind in CORRUPTIONS:
            toks, masks = [], []
            for img, gt in zip(test["images"], test["masks"]):
                im, mk = corrupt(img, gt, kind)
                tok, grid, mask = fov.coarse_tokens(im, cat)
                toks.append((tok.cpu(), grid, mask))
                masks.append(mk)
            rep["corr"][kind] = (toks, masks)
    return rep


def prepare_val(fov: FoveatedPrimary, ds: str, cat: str, seed: int) -> list:
    """val_normal pool of this seed (it depends on the seed, not on K)."""
    return [(fov.coarse_tokens(im, cat), im.shape[:2]) for im in (load_rgb(p) for p in ValNormalSet(ds, cat, seed).images)]


def coarse_pass(fov, reps):
    d = [fov.coarse_scores(tok.to(fov.device), mask) for tok, grid, mask in reps]
    return d, np.array([mean_top1p(x) for x in d])


def evaluate_unit(fov: FoveatedPrimary, test: dict, rep: dict, ds: str, cat: str, k: int, seed: int) -> dict:
    seed_everything(seed)
    supports = [load_rgb(p) for p in load_split(ds, k, seed)["categories"][cat]["support"]]
    t0 = time.perf_counter()
    norm = fov.fit(supports, cat)
    t_fit = time.perf_counter() - t0
    d, img_scores = coarse_pass(fov, rep["coarse"])
    df = [fov.fine_scores(ft.to(fov.device), fv) for ft, fv in zip(rep["fine"], rep["fvalid"])]
    fov_res, raw_maps = {}, None
    for B in BUDGETS:
        grids, sel_n = [], []
        for di, (tok, grid, mask), dfi, fv, org in zip(d, rep["coarse"], df, rep["fvalid"], rep["origins"]):
            m, sel = fov.foveated_map(di, grid, dfi, fv, org, B)
            grids.append(m)
            sel_n.append(len(sel))
        met, maps = _metrics(test, img_scores, grids)
        met["mean_tiles_refined"] = float(np.mean(sel_n))
        met["mean_tiles_available"] = float(np.mean([len(o) for o in rep["origins"]]))
        fov_res[str(B)] = met
        if B == 0:
            raw_maps = [m * norm.coarse[1] + norm.coarse[0] for m in maps]   # back to raw scale (affine)
    out672 = fov.single672.score(rep["r672"])
    met672, _ = _metrics(test, out672.image_scores, out672.patch_maps)
    meta = {"dataset": ds, "category": cat, "k": k, "seed": seed, "system": fov.config(),
            "normalizers": {"coarse": norm.coarse, "fine": norm.fine, "image": norm.image,
                            "n_reference_units": norm.n_reference_units},
            "fit_seconds": t_fit, "environment": environment_fingerprint(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(_out("foveation", ds, k, seed, cat), {**meta, "foveated": fov_res, "single_672": met672})
    # ---- P4 scores
    normal = [i for i, y in enumerate(test["labels"]) if y == 0]
    if rep.get("val_seed") != seed:
        rep["val"], rep["val_seed"] = prepare_val(fov, ds, cat, seed), seed
    vd, vs = coarse_pass(fov, [v[0] for v in rep["val"]])
    vtails = [tail_curve(patch_map_to_pixels(x.reshape(v[0][1]), v[1])) for x, v in zip(vd, rep["val"])]
    atomic_write_json(_out("p4_scores", ds, k, seed, cat), {
        **meta, "tail_fracs": TAIL_FRACS.tolist(), "test_image_scores_raw": img_scores.tolist(),
        "test_labels": list(map(int, test["labels"])), "test_normal_tails_raw": [tail_curve(raw_maps[i]) for i in normal],
        "val_normal_image_scores_raw": vs.tolist(), "val_normal_tails_raw": vtails,
        "per_category_crc_units": norm.n_reference_units})
    # ---- corruption robustness (descriptive)
    if k in CORR_SHOTS and rep["corr"]:
        cres = {}
        for kind, (toks, masks) in rep["corr"].items():
            dc, sc = coarse_pass(fov, toks)
            tt = dict(test, masks=masks)
            cres[kind], _ = _metrics(tt, sc, [x.reshape(g) for x, (_, g, _) in zip(dc, toks)])
        atomic_write_json(_out("corruption", ds, k, seed, cat), {**meta, "corruptions": cres})
    return {"B0_aupro": fov_res["0"]["aupro"], "Bmax_aupro": fov_res[str(BUDGETS[-1])]["aupro"],
            "aupro_672": met672["aupro"], "image_auroc": fov_res["0"]["image_auroc"]}


def run(datasets, shots, seeds, auto_resume: bool, log, categories=None) -> None:
    state = ResumableState(CHECKPOINTS / "phase4_primary.state.json", resume=auto_resume,
                           meta={"system": "foveated primary + 672 + P4 + corruption"})
    fov = None
    for ds in datasets:
        cats = list(load_split(ds, 1, seeds[0])["categories"])
        cats = [c for c in cats if not categories or c in categories]
        for cat in cats:
            todo = [(k, s) for s in seeds for k in shots if not state.is_done(f"{ds}|{cat}|{k}|{s}")]
            if not todo:
                continue
            if fov is None:
                fov = FoveatedPrimary(ds, half=True, with_672=True)
            fov.set_dataset(ds)
            t0 = time.perf_counter()
            test = load_test_category(ds, cat)
            rep = prepare_category(fov, test, ds, cat, corr=any(k in CORR_SHOTS for k, _ in todo))
            log.info(f"phase4 {ds}/{cat}: {len(test['images'])} test images prepared in {time.perf_counter() - t0:.0f} s; "
                     f"{len(todo)} units pending")
            for k, s in todo:
                info = evaluate_unit(fov, test, rep, ds, cat, k, s)
                state.mark_done(f"{ds}|{cat}|{k}|{s}", info=info)
            log.info(f"phase4 {ds}/{cat} done; last unit {info}")
            del test, rep
            torch.cuda.empty_cache()
