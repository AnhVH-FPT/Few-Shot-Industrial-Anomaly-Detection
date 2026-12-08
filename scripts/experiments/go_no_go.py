"""Phase 3, task 3.3: Go/No-Go pilot on the synthetic-geometric development proxy (plan Section 5, with proxy v2.0
of amendment v3 and the method of amendment v4). No test split is read; MPDD is not read.

Data per development dataset: the geometry categories G (MVTec AD: screw, metal_nut, transistor, cable; VisA:
pcb1-pcb4), seeds {42, 123, 456, 789, 2026}, K in {1, 2}; proxy v2.0 at scale 0.4445: 16 val_normal normals,
16 geometric and 16 non-geometric synthetic anomalies per (category, seed). ViT-B/14, 448 px, with the configuration
selected for that dataset (configs/experiments/selected/<dataset>.yaml, selected on the other dataset's proxy).

GO if all hold (plan Section 5):
1. variant (c) beats (a) in synthetic-geometric I-AUROC with Holm-adjusted p < 0.05 for each dataset and K in {1, 2}
   (4 two-sided Wilcoxon signed-rank tests, pratt, over 20 (category, seed) pairs, one Holm family);
2. the median paired improvement is at least +1.0 AUROC point in each of the four tests;
3. no harm: on the synthetic non-geometric anomalies of the same categories, the mean change of (e) relative to (a)
   is at least -0.5 points (checked for each dataset and K).
Otherwise NO-GO: pivot to P3 + P4 (plan Section 5).

Usage: python scripts/experiments/go_no_go.py --auto-resume
"""
from __future__ import annotations

import argparse
import hashlib
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml

from fsiad.backbones.dinov2 import DINOv2Extractor
from fsiad.metrics.screening import auroc_batch
from fsiad.metrics.stats import test_family
from fsiad.models import engine as E
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, CONFIGS, LOGS, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything
from select_hparams import SEEDS, unit_tensors

G = {"mvtec_ad": ("screw", "metal_nut", "transistor", "cable"), "visa": ("pcb1", "pcb2", "pcb3", "pcb4")}
SHOTS = (1, 2)
OUT = RESULTS / "go_no_go.json"
CELLS = RESULTS / "go_no_go_cells.json"


def load_selected(ds):
    path = CONFIGS / "experiments" / "selected" / f"{ds}.yaml"
    text = path.read_text(encoding="utf-8")
    frozen = read_json(LOGS / "system" / "frozen_plans.json")["selected_configs"]["phase3_v1"]["files"][ds]
    if hashlib.sha256(text.encode()).hexdigest() != frozen["sha256"]:
        raise RuntimeError(f"{path} does not match its frozen hash")
    return yaml.safe_load(text)["config"]


def unit(ext, ds, cat, seed, cfg):
    tok, sup, masks, labels, types = unit_tensors(ext, ds, cat, seed, max(SHOTS))
    types = np.array(types)
    geo = np.array([t == "good" or t.startswith("geo_") for t in types])
    non = np.array([t == "good" or t.startswith("nongeo_") for t in types])
    out = {}
    for K in SHOTS:
        for tau, rho, w, fused, hw, ex in _iter(tok, sup, K, ds, cat, seed, cfg):
            s_e = E.top_q(fused[0, 0, 0], cfg["q"])
            s_a = E.top_q(ex["a"], cfg["q"])
            s_c = E.top_q(ex["c"][cfg["gamma"]], cfg["q"])
            S = torch.stack([s_a, s_c, s_e])
            out[str(K)] = {"geo": dict(zip("ace", auroc_batch(S[:, geo], labels[geo]).tolist())),
                      "nongeo": dict(zip("ace", auroc_batch(S[:, non], labels[non]).tolist())),
                      "pos_used_frac": ex["used_frac"]}
    return out


def _iter(tok, sup, K, ds, cat, seed, cfg):
    from select_hparams import iterate_scores
    return iterate_scores(tok, sup, K, cfg["L"], ds, cat, seed, [cfg["tau"]], [cfg["rho"]], [cfg["w"]], [cfg["gamma"]],
                          [cfg["k_sigma"]], [cfg["r"]], variants=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("go_no_go", run_log=LOGS / "runs" / "go_no_go.log")
    state = ResumableState(CHECKPOINTS / "go_no_go.state.json", resume=args.auto_resume)
    cells = (read_json(CELLS, {}) if args.auto_resume else {}) or {}
    ext = DINOv2Extractor("vitb14", layers=(11,), device="cuda", half=True)
    cfgs = {ds: load_selected(ds) for ds in G}
    for ds, cats in G.items():
        for cat in cats:
            for seed in SEEDS:
                key = f"{ds}|{cat}|{seed}"
                if state.is_done(key):
                    continue
                seed_everything(seed)
                cells[key] = unit(ext, ds, cat, seed, cfgs[ds])
                atomic_write_json(CELLS, cells)
                state.mark_done(key)
                log.info(f"{key}: {cells[key]}")
    comps, nh, med = {}, {}, {}
    for ds, cats in G.items():
        for K in SHOTS:
            keys = [f"{ds}|{c}|{s}" for c in cats for s in SEEDS]
            a = [cells[k][str(K)]["geo"]["a"] for k in keys]
            c = [cells[k][str(K)]["geo"]["c"] for k in keys]
            comps[f"{ds}_k{K}"] = (c, a)
            ea = [cells[k][str(K)]["nongeo"]["e"] - cells[k][str(K)]["nongeo"]["a"] for k in keys]
            nh[f"{ds}_k{K}"] = float(np.mean(ea))
    fam = test_family(comps)
    crit = {}
    for n, r in fam["tests"].items():
        crit[n] = {"holm_p_below_0.05_and_positive": bool(r["reject_h0"] and r["median_diff"] > 0),
                   "median_improvement_at_least_1pt": bool(r["median_diff"] >= 0.01),
                   "no_harm_nongeo_mean_change_e_minus_a": nh[n], "no_harm_ok": bool(nh[n] >= -0.005)}
    go = all(v["holm_p_below_0.05_and_positive"] and v["median_improvement_at_least_1pt"] and v["no_harm_ok"]
             for v in crit.values())
    desc = {}
    for ds, cats in G.items():
        for K in SHOTS:
            keys = [f"{ds}|{c}|{s}" for c in cats for s in SEEDS]
            g = lambda part, v: float(np.mean([cells[k][str(K)][part][v] for k in keys]))
            desc[f"{ds}_k{K}"] = {f"{part}_{v}": g(part, v) for part in ("geo", "nongeo") for v in "ace"}
    res = {"decision": "GO" if go else "NO-GO", "rule": "plan Section 5 (proxy v2.0 of amendment v3; method of v4)",
           "selected_configs": cfgs, "family_c_vs_a_geometric": fam, "criteria": crit, "descriptive_means": desc,
           "pivot_if_no_go": "P3 + P4 (plan Section 5)", "environment": environment_fingerprint(),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    log.info(f"decision: {res['decision']}")


if __name__ == "__main__":
    main()
