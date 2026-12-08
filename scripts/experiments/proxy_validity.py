"""Phase 2 (PI instruction 2026-12-04): validity of the frozen synthetic development proxy v1.1.

Phase 3 selects hyper-parameters and takes the Go/No-Go decision on the synthetic proxy only (plan Section 3).
This script checks, before any Phase 3 work, whether the proxy ranks methods the way the real benchmarks do:

1. ``--stage run``: every core baseline is fitted on the K supports of each (dataset, category, seed) and scored on
   that seed's proxy set (16 val_normal normals + 16 geometric + 16 non-geometric synthetic anomalies). Only
   support and val_normal images are read (no locked test data). Results:
   outputs/results/proxy_baselines/<method>/<dataset>/k<K>/seed<seed>/<category>.json
2. ``--stage analyze``: Spearman rank correlation between proxy and real (test) I-AUROC of the baselines, across
   methods (per dataset and K) and across (method, category) cells; and the sign agreement of the geometry effect
   (AnomalyDINO agnostic minus no-aug) between proxy-geometric and real geometry subsets.
   Output: outputs/results/proxy_validity.json

The proxy is frozen (generator v1.1, recipes hashed); nothing here changes it or selects anything for the
proposed method. The analysis reads the already computed baseline test results only as a validity report.

Usage:  python scripts/experiments/proxy_validity.py --stage run --methods ... --auto-resume
        python scripts/experiments/proxy_validity.py --stage analyze
"""
from __future__ import annotations

import argparse
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
from scipy.stats import spearmanr

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import BASELINE_RESULTS, compute_unit
from fsiad.metrics.evaluate import write_metrics_json
from fsiad.synthetic.proxy import load_recipe, materialize
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, RESULTS
from run_baselines import METHODS, build

OUT = RESULTS / "proxy_baselines"
PROXY = {"version": "1.1", "scale": 1.0}   # set by --proxy-version / --proxy-scale
DATASETS = ("mvtec_ad", "visa")            # the proxy is defined on the two development datasets
SHOTS = (1, 4)
SEEDS = (42, 123, 456, 789, 2026)
GEOMETRY = {"mvtec_ad": ["screw", "metal_nut", "transistor", "cable"], "visa": ["pcb1", "pcb2", "pcb3", "pcb4"]}


def proxy_set(ds: str, cat: str, seed: int) -> dict:
    r = load_recipe(ds, cat, seed, PROXY["version"], PROXY["scale"])
    images, masks, labels, types = [], [], [], []
    for it in r["normals"] + r["anomalies"]:
        img, m = materialize(it)
        images.append(img)
        masks.append(m)
        labels.append(int(it["label"]))
        types.append("good" if it["label"] == 0 else ("geo_" if it.get("geometric") else "nongeo_") + it["type"])
    return {"images": images, "masks": masks, "labels": labels, "defect_types": types}


def run(methods, auto_resume: bool, log) -> None:
    for name in methods:
        state = ResumableState(CHECKPOINTS / f"proxy{PROXY['tag']}_{name}.state.json", resume=auto_resume, meta={"method": name})
        method = None
        for ds in DATASETS:
            cats = list(load_split(ds, 1, 42)["categories"])
            for cat in cats:
                for seed in SEEDS:
                    todo = [k for k in SHOTS if not state.is_done(f"{ds}|{cat}|{k}|{seed}")]
                    if not todo:
                        continue
                    if method is None:
                        method = build(name, True)
                    if hasattr(method, "dataset"):
                        method.dataset = ds
                    data = proxy_set(ds, cat, seed)
                    rep = method.prepare_test(data["images"], cat)
                    for k in todo:
                        sup = load_split(ds, k, seed)["categories"][cat]["support"]
                        metrics, profile, cfg = compute_unit(method, data, rep, cat, sup, seed)
                        write_metrics_json(OUT / name / ds / f"k{k}" / f"seed{seed}" / f"{cat}.json", method=name,
                                           dataset=ds, category=cat, k=k, seed=seed, config=cfg, metrics=metrics,
                                           profile=profile)
                        state.mark_done(f"{ds}|{cat}|{k}|{seed}", info={"image_auroc": metrics["image_auroc"]})
                log.info(f"proxy {name} {ds}/{cat} done")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        del method


def _load(root, m, ds, k, s, c):
    p = root / m / ds / f"k{k}" / f"seed{s}" / f"{c}.json"
    return json.loads(p.read_text(encoding="utf-8"))["metrics"] if p.exists() else None


def _type_auroc(metrics: dict, prefix: str) -> float | None:
    dt = metrics.get("defect_type_auroc") or {}
    v = [x["image_auroc"] for t, x in dt.items() if t.startswith(prefix) and x and x.get("image_auroc") is not None]
    return float(np.mean(v)) if v else None


def analyze(log) -> None:
    res = {"across_methods": {}, "across_cells": {}, "geometry_effect": {}}
    for ds in DATASETS:
        cats = list(load_split(ds, 1, 42)["categories"])
        for k in SHOTS:
            prox, real, cells_p, cells_r = {}, {}, [], []
            for m in METHODS:
                pm, rm = [], []
                for c in cats:
                    pv = [_load(OUT, m, ds, k, s, c) for s in SEEDS]
                    rv = [_load(BASELINE_RESULTS, m, ds, k, s, c) for s in SEEDS]
                    if any(x is None for x in pv + rv):
                        break
                    pc = float(np.mean([x["image_auroc"] for x in pv]))
                    rc = float(np.mean([x["image_auroc"] for x in rv]))
                    pm.append(pc)
                    rm.append(rc)
                    cells_p.append(pc)
                    cells_r.append(rc)
                else:
                    prox[m], real[m] = float(np.mean(pm)), float(np.mean(rm))
            if len(prox) >= 3:
                ms = sorted(prox)
                rho, p = spearmanr([prox[m] for m in ms], [real[m] for m in ms])
                res["across_methods"][f"{ds}|k{k}"] = {"n_methods": len(ms), "spearman_rho": float(rho), "p_value": float(p),
                                                        "proxy": prox, "real": real}
                rho2, p2 = spearmanr(cells_p, cells_r)
                res["across_cells"][f"{ds}|k{k}"] = {"n_cells": len(cells_p), "spearman_rho": float(rho2), "p_value": float(p2)}
                log.info(f"{ds} K={k}: rho(methods)={rho:.2f} (n={len(ms)}), rho(cells)={rho2:.2f} (n={len(cells_p)})")
            # geometry effect: agnostic minus no-aug (AnomalyDINO-S and -B), proxy geometric anomalies vs real G subset
            for v in ("vits14", "vitb14"):
                a, b = f"anomalydino_{v}_agnostic", f"anomalydino_{v}_no_aug"
                pa, pb, ra, rb = [], [], [], []
                for c in GEOMETRY[ds]:
                    for s in SEEDS:
                        xa, xb = _load(OUT, a, ds, k, s, c), _load(OUT, b, ds, k, s, c)
                        ya, yb = _load(BASELINE_RESULTS, a, ds, k, s, c), _load(BASELINE_RESULTS, b, ds, k, s, c)
                        if None in (xa, xb, ya, yb):
                            continue
                        ga, gb = _type_auroc(xa, "geo_"), _type_auroc(xb, "geo_")
                        if ga is None or gb is None:
                            continue
                        pa.append(ga), pb.append(gb), ra.append(ya["image_auroc"]), rb.append(yb["image_auroc"])
                if pa:
                    dp, dr = 100 * (np.mean(pa) - np.mean(pb)), 100 * (np.mean(ra) - np.mean(rb))
                    res["geometry_effect"][f"{ds}|k{k}|{v}"] = {"proxy_geo_delta_pts": float(dp), "real_G_delta_pts": float(dr),
                                                               "same_sign": bool(np.sign(dp) == np.sign(dr)), "n": len(pa)}
    res["note"] = ("Validity report of the frozen proxy v1.1; no selection is made from it. Proxy I-AUROC uses 16 normals "
                   "and 32 synthetic anomalies per (category, seed); geometric AUROC averages the displacement and "
                   "rotation types.")
    res["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["proxy"] = {"version": PROXY["version"], "scale": PROXY["scale"]}
    atomic_write_json(RESULTS / f"proxy_validity{PROXY['tag']}.json", res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["run", "analyze"], required=True)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--proxy-version", default="1.1", choices=["1.1", "2.0"])
    ap.add_argument("--proxy-scale", type=float, default=1.0)
    args = ap.parse_args()
    global OUT
    PROXY.update(version=args.proxy_version, scale=args.proxy_scale,
                 tag="" if args.proxy_version == "1.1" else f"_v{args.proxy_version}_s{args.proxy_scale:.4f}")
    if PROXY["tag"]:
        OUT = RESULTS / f"proxy_baselines{PROXY['tag']}"
    log = get_logger("proxy_validity")
    if args.stage == "run":
        run(args.methods, args.auto_resume, log)
    else:
        analyze(log)


if __name__ == "__main__":
    main()
