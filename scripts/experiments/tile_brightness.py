"""Task 5.11 (accepted proposal P4-7): does the score-scale mismatch between the two views explain why foveation does not
beat the 672-px pass? Development data only: support images, val_normal and the synthetic proxy v2.0 (scale 0.4445) of
MVTec AD and VisA. No test image is read, and the result changes no verdict and no system.

Fixed before the first run, at B = 8, K in {1, 8}, seeds 42 and 123:

* Level.  On val_normal images, fine-minus-coarse normalized score: median over all valid tokens of all tiles (no selection).
* Seam.   On val_normal images, mean score in the one-token ring inside the refined region minus the ring outside it, for the
          fused map and for the coarse map. Their difference is the step that the fusion adds.
* Harm.   On the proxy, AUPRO of four maps: coarse (B = 0), ``max`` (the plan), ``matched`` (max after the median
          fine-minus-coarse difference of each tile is subtracted) and ``fine`` (fine score replaces the coarse score).

Two tests over the 27 categories (values averaged over K and seed first; Wilcoxon, pratt, Holm over 2):
  T1  seam step added by the fusion differs from 0.   T2  AUPRO of ``matched`` differs from ``max``.
The hypothesis "brighter tiles, and they cost accuracy" is supported only if T1 is significant with a positive step AND T2 is
significant in favor of ``matched``. If only T1 holds, tiles are brighter but the step is not shown to cost accuracy.

Missing values (rule added after the first summary, which gave NaN for T1): the seam step is undefined when the refined region
covers the whole foreground, because no valid token lies outside it. Such units are left out of T1, for both maps. A category
without any defined unit is left out of T1. T2 uses all categories.

    python scripts/experiments/tile_brightness.py --auto-resume
Output: outputs/results/phase4_followup/tile_brightness/{units/, summary.json}
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import load_rgb
from fsiad.metrics.core import aupro
from fsiad.metrics.evaluate import patch_map_to_pixels
from fsiad.metrics.stats import test_family
from fsiad.models.foveated import TILE_TOK, FoveatedPrimary, fuse, select_tiles, upsample2
from fsiad.synthetic.proxy import load_recipe, materialize
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything

OUT = RESULTS / "phase4_followup" / "tile_brightness"
B, SHOTS, SEEDS, PROXY = 8, (1, 8), (42, 123), ("2.0", 0.4445)
MAPS = ("coarse", "max", "matched", "fine")


def tile_offsets(up: np.ndarray, fn: np.ndarray, fv: np.ndarray, origins) -> np.ndarray:
    """Median fine-minus-coarse difference of each tile over its valid tokens (0 for a tile without valid tokens)."""
    return np.array([np.median((fn[i] - up[y:y + TILE_TOK, x:x + TILE_TOK])[fv[i]]) if fv[i].any() else 0.0
                     for i, (y, x) in enumerate(origins)], np.float32)


def four_maps(cn: np.ndarray, fn: np.ndarray, fv: np.ndarray, origins, sel) -> dict[str, np.ndarray]:
    up = upsample2(cn)
    fine = fuse(np.full(cn.shape, -1e9, np.float32), fn, fv, origins, sel)            # -1e9 where no fine score exists
    return {"coarse": up, "max": fuse(cn, fn, fv, origins, sel),
            "matched": fuse(cn, fn - tile_offsets(up, fn, fv, origins)[:, None, None], fv, origins, sel),
            "fine": np.where(fine > -1e8, fine, up)}


def seam_step(m: np.ndarray, region: np.ndarray, valid: np.ndarray) -> float:
    k, r = np.ones((3, 3), np.uint8), region.astype(np.uint8)
    inner = region & ~cv2.erode(r, k, borderValue=1).astype(bool) & valid
    outer = cv2.dilate(r, k).astype(bool) & ~region & valid
    return float(m[inner].mean() - m[outer].mean()) if inner.any() and outer.any() else float("nan")


def unit(fov: FoveatedPrimary, ds: str, cat: str, k: int, seed: int) -> dict:
    seed_everything(seed)
    norm = fov.fit([load_rgb(p) for p in load_split(ds, k, seed)["categories"][cat]["support"]], cat)
    r = load_recipe(ds, cat, seed, *PROXY)
    pix, masks, level, seam = {m: [] for m in MAPS}, [], [], []
    for item in r["normals"] + r["anomalies"]:
        img, gt = materialize(item)
        tok, grid, mask = fov.coarse_tokens(img, cat)
        ft, origins = fov.fine_tiles(img, grid)
        fv = fov.fine_valid(mask, grid, origins)
        d = fov.coarse_scores(tok, mask).reshape(grid)
        cn = ((d - norm.coarse[0]) / norm.coarse[1]).astype(np.float32)
        fn = ((fov.fine_scores(ft, fv) - norm.fine[0]) / norm.fine[1]).astype(np.float32)
        sel = select_tiles(upsample2(d), origins, B)
        maps = four_maps(cn, fn, fv, origins, sel)
        for m in MAPS:
            pix[m].append(patch_map_to_pixels(maps[m], gt.shape))
        masks.append(gt)
        if item["label"] == 0:
            up = maps["coarse"]
            diff = np.concatenate([(fn[i] - up[y:y + TILE_TOK, x:x + TILE_TOK])[fv[i]] for i, (y, x) in enumerate(origins)])
            if diff.size:
                level.append(float(np.median(diff)))
            region = np.zeros(up.shape, bool)
            for i in sel:
                y, x = origins[i]
                region[y:y + TILE_TOK, x:x + TILE_TOK] = True
            valid = np.kron(mask.reshape(grid), np.ones((2, 2), bool)).astype(bool)
            seam.append([seam_step(maps[m], region, valid) for m in ("coarse", "max", "matched")])
    s = np.nanmean(np.array(seam), axis=0)
    return {"dataset": ds, "category": cat, "k": k, "seed": seed, "n_normal": len(r["normals"]), "n_synthetic": len(r["anomalies"]),
            "fine_minus_coarse_median": float(np.mean(level)), "seam_step": dict(zip(("coarse", "max", "matched"), map(float, s))),
            "aupro": {m: float(aupro(masks, pix[m])) for m in MAPS}}


def summarize(units: dict, log) -> dict:
    cats = sorted({(u["dataset"], u["category"]) for u in units.values()})
    pick = lambda f, c: np.array([f(u) for u in units.values() if (u["dataset"], u["category"]) == c], float)  # noqa: E731
    nm = lambda v: float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")  # noqa: E731
    col = lambda f: np.array([nm(pick(f, c)) for c in cats])  # noqa: E731
    defined = [u for u in units.values() if np.isfinite(list(u["seam_step"].values())).all()]
    sc, sm = col(lambda u: u["seam_step"]["coarse"]), col(lambda u: u["seam_step"]["max"])
    au = {m: 100 * col(lambda u, m=m: u["aupro"][m]) for m in MAPS}
    t = test_family({"T1_seam_step_fused_vs_coarse": (sm[np.isfinite(sm)], sc[np.isfinite(sm)]), "T2_aupro_matched_vs_max": (au["matched"], au["max"])})
    t1, t2 = t["tests"].values()
    ok1, ok2 = t1["reject_h0"] and t1["median_diff"] > 0, t2["reject_h0"] and t2["median_diff"] > 0
    lvl = col(lambda u: u["fine_minus_coarse_median"])
    return {"tests": t, "tiles_brighter": bool(ok1), "matching_improves_aupro": bool(ok2), "hypothesis_supported": bool(ok1 and ok2),
            "descriptive": {"fine_minus_coarse_median_over_categories": float(np.median(lvl)), "n_categories_fine_level_higher": int((lvl > 0).sum()),
                            "n_categories": len(cats), "n_units": len(units), "n_units_seam_defined": len(defined),
                            "n_categories_aupro_matched_higher": int((au["matched"] > au["max"]).sum()), "mean_aupro_by_k": {str(k): {m: 100 * float(np.mean([u["aupro"][m] for u in units.values() if u["k"] == k]))
                                                                                   for m in MAPS} for k in SHOTS},
                            "mean_seam_step": {m: float(np.mean([u["seam_step"][m] for u in defined])) for m in ("coarse", "max", "matched")},
                            "per_category": {f"{d}|{c}": {"fine_minus_coarse": float(lvl[i]), "seam_step_added": float(sm[i] - sc[i]),
                                                          **{f"aupro_{m}": float(au[m][i]) for m in MAPS}} for i, (d, c) in enumerate(cats)}}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("tile_brightness", run_log=LOGS / "runs" / "tile_brightness.log")
    fov, units = None, {}
    for ds in ("mvtec_ad", "visa"):
        for cat in load_split(ds, 1, 42)["categories"]:
            for k in SHOTS:
                for s in SEEDS:
                    p = OUT / "units" / ds / f"k{k}" / f"seed{s}" / f"{cat}.json"
                    u = read_json(p) if args.auto_resume else None
                    if u is None:
                        fov = fov or FoveatedPrimary(ds, with_672=False)
                        fov.set_dataset(ds)
                        u = unit(fov, ds, cat, k, s)
                        atomic_write_json(p, u)
                        log.info(f"{ds}/{cat} K={k} seed={s}: seam {u['seam_step']}, AUPRO {u['aupro']}")
                    units[(ds, cat, k, s)] = u
    res = summarize(units, log)
    atomic_write_json(OUT / "summary.json", {
        "status": "exploratory mechanism test on development data (accepted proposal P4-7); rules fixed before the run; H2' stays not supported",
        "settings": {"B": B, "shots": SHOTS, "seeds": SEEDS, "proxy": PROXY}, **res, "environment": environment_fingerprint(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info(f"T1 tiles brighter {res['tiles_brighter']}, T2 matching improves AUPRO {res['matching_improves_aupro']}, supported {res['hypothesis_supported']}")


if __name__ == "__main__":
    main()
