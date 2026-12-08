"""Plan amendment v3, Section 9.2: build synthetic proxy v2.0 and apply its pre-declared acceptance criterion.

Criterion (declared in the frozen plan v3 before any v2 sample was scored; reads no test data):
  reference detector AnomalyDINO-B without augmentation, K = 1, seeds {42, 123, 456, 789, 2026};
  statistic = mean geometric-type AUROC on proxy v2 per development dataset (MVTec AD, VisA);
  accept if the statistic lies in [0.70, 0.92] for both datasets.

Adjustment rule (declared here before the first attempt was scored): at most two adjustments of the single
magnitude factor ``scale`` (attempt 1: scale 1.0). If any dataset is above 0.92, the next scale is the current scale
x 2/3 (finer anomalies); if any dataset is below 0.70, the next scale is the current scale x 1.5; if one dataset is
above and the other below, the proxy is rejected at once. After three attempts without acceptance the proxy is
rejected and the Go/No-Go uses the synthetic-only fallback of Section 9.3. Every attempt is logged to
outputs/results/proxy_v2_acceptance.json.

Geometric AUROC: per (category, seed), the image AUROC of the 16 normals against the 16 geometric anomalies.

Usage:  python scripts/experiments/proxy_v2_acceptance.py --auto-resume
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import compute_unit
from fsiad.synthetic.proxy import build_recipe_v2, load_recipe, materialize, recipe_path
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import seed_everything
from run_baselines import build

OUT = RESULTS / "proxy_v2_acceptance.json"
DATASETS = ("mvtec_ad", "visa")
SEEDS = (42, 123, 456, 789, 2026)
REFERENCE = "anomalydino_vitb14_no_aug"
LOW, HIGH = 0.70, 0.92
MAX_ATTEMPTS = 3


def geo_auroc(method, ds, cat, seed, scale, log) -> float:
    if not recipe_path(ds, cat, seed, "2.0", scale).exists():
        build_recipe_v2(ds, cat, seed, scale)
    r = load_recipe(ds, cat, seed, "2.0", scale)
    items = r["normals"] + [a for a in r["anomalies"] if a["geometric"]]
    pairs = [materialize(it) for it in items]
    data = {"images": [x[0] for x in pairs], "masks": [x[1] for x in pairs], "labels": [it["label"] for it in items],
            "defect_types": ["good" if it["label"] == 0 else it["type"] for it in items]}
    seed_everything(seed)
    sup = load_split(ds, 1, seed)["categories"][cat]["support"]
    metrics, _, _ = compute_unit(method, data, method.prepare_test(data["images"], cat), cat, sup, seed)
    return float(metrics["image_auroc"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("proxy_v2_acceptance")
    res = read_json(OUT) if (args.auto_resume and OUT.exists()) else None
    res = res or {"criterion": {"reference": REFERENCE, "k": 1, "seeds": list(SEEDS), "accept_range": [LOW, HIGH]},
                  "attempts": [], "decision": None}
    method = build(REFERENCE, True)
    if not res["attempts"]:
        scale = 1.0
    elif "mean_geometric_auroc" not in res["attempts"][-1]:   # resume an interrupted attempt
        scale = res["attempts"][-1]["scale"]
    else:
        scale = res["attempts"][-1].get("next_scale")
    while res["decision"] is None and scale is not None:
        att = next((a for a in res["attempts"] if a["scale"] == scale), None)
        if att is None:
            att = {"scale": scale, "cells": {}}
            res["attempts"].append(att)
        for ds in DATASETS:
            method.dataset = ds
            for cat in load_split(ds, 1, 42)["categories"]:
                for seed in SEEDS:
                    key = f"{ds}|{cat}|{seed}"
                    if key in att["cells"]:
                        continue
                    att["cells"][key] = geo_auroc(method, ds, cat, seed, scale, log)
                    atomic_write_json(OUT, res)
                log.info(f"scale {scale}: {ds}/{cat} done")
        stat = {ds: float(np.mean([v for k, v in att["cells"].items() if k.startswith(ds + "|")])) for ds in DATASETS}
        att["mean_geometric_auroc"] = stat
        above = [d for d, v in stat.items() if v > HIGH]
        below = [d for d, v in stat.items() if v < LOW]
        log.info(f"attempt scale={scale}: {stat}")
        if not above and not below:
            res["decision"] = {"accepted": True, "scale": scale}
            att["next_scale"] = None
        elif (above and below) or len(res["attempts"]) >= MAX_ATTEMPTS:
            res["decision"] = {"accepted": False, "reason": "criterion not met; fallback of plan Section 9.3 applies"}
            att["next_scale"] = None
        else:
            att["next_scale"] = round(scale * (2 / 3 if above else 1.5), 4)
        scale = att["next_scale"]
        res["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(OUT, res)
    log.info(f"decision: {res['decision']}")


if __name__ == "__main__":
    main()
