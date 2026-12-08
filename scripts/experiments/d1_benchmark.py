"""Phase 4 / Step 4.1: D1 descriptive benchmark (plan v5, Section 11.5).

All evaluated systems x {MVTec AD, VisA, MPDD} x K in {1, 2, 4, 8} x five seeds, with the metrics of Section 6.3
(I-AUROC, I-AP, I-F1max, P-AUROC, AUPRO@0.3). Aggregation follows the pre-registered reporting rule: per seed the
category-averaged metric, then mean +/- std over the five seeds; per-category means over seeds are kept.

Paired comparisons with the primary system (AnomalyDINO ViT-B/14, agnostic) are a SECONDARY family per dataset:
every (system, K, metric) comparison of one dataset enters one Holm-Bonferroni family. Unit of analysis: (category,
seed) pairs; two-sided Wilcoxon signed-rank (zero_method "pratt"); bootstrap 95% CI of the median difference; rank-
biserial r. D1 is descriptive; it makes no confirmatory claim and informs no selection.

This script only reads per-category result files written by run_baselines.py (the locked-test entry point); it
reads no image or mask. Output: outputs/results/d1_benchmark.json.

Usage (from repository root):
    python scripts/experiments/d1_benchmark.py
"""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import result_path
from fsiad.metrics.stats import bootstrap_median_ci, rank_biserial, test_family
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint
from run_baselines import EXTRA_METHODS, METHODS, SENSITIVITY_METHODS

PRIMARY = "anomalydino_vitb14_agnostic"
DATASETS = ("mvtec_ad", "visa", "mpdd")
SHOTS = (1, 2, 4, 8)
SEEDS = (42, 123, 456, 789, 2026)
METRICS = ("image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "aupro")
SYSTEMS = tuple(METHODS) + tuple(EXTRA_METHODS) + tuple(SENSITIVITY_METHODS)
# Phase 2 ran the ViT-L sensitivity rows at K = 1 and 8 only (P2 report, accepted P2-5); those cells are not missing.
NOT_RUN_BY_DESIGN = {(m, k) for m in ("subspacead_vitl14", "anomalydino_vitl14_agnostic") for k in (2, 4)}
OUT = RESULTS / "d1_benchmark.json"


def load_cells(method: str, ds: str, k: int) -> dict[tuple[str, int], dict] | None:
    cats = list(load_split(ds, 1, SEEDS[0])["categories"])
    out = {}
    for s in SEEDS:
        for c in cats:
            p = result_path(method, ds, k, s, c)
            if not p.exists():
                return None
            r = json.loads(p.read_text(encoding="utf-8"))
            out[(c, s)] = {"metrics": {m: float(r["metrics"][m]) for m in METRICS}, "profile": r["profile"],
                           "config_hash": r.get("config_hash")}
    return out


def aggregate(cells: dict[tuple[str, int], dict]) -> dict:
    cats = sorted({c for c, _ in cells})
    per_seed = {m: [float(np.mean([cells[(c, s)]["metrics"][m] for c in cats])) for s in SEEDS] for m in METRICS}
    return {"mean": {m: float(np.mean(v)) for m, v in per_seed.items()},
            "std": {m: float(np.std(v, ddof=1)) for m, v in per_seed.items()},
            "per_seed": per_seed,
            "per_category_mean": {c: {m: float(np.mean([cells[(c, s)]["metrics"][m] for s in SEEDS])) for m in METRICS}
                                  for c in cats},
            "latency_ms_mean": float(np.mean([v["profile"]["approx_latency_ms_per_image"] for v in cells.values()])),
            "peak_vram_gb_max": float(np.max([v["profile"]["peak_vram_allocated_gb_fit_and_score"] or 0.0
                                              for v in cells.values()])),
            "n_categories": len(cats), "config_hashes": sorted({str(v["config_hash"]) for v in cells.values()})}


def main() -> None:
    log = get_logger("d1_benchmark")
    table, missing, families = {}, [], {}
    cache: dict[tuple[str, str, int], dict] = {}
    for m in SYSTEMS:
        for ds in DATASETS:
            for k in SHOTS:
                if (m, k) in NOT_RUN_BY_DESIGN:
                    continue
                cells = load_cells(m, ds, k)
                if cells is None:
                    missing.append(f"{m}|{ds}|k{k}")
                    continue
                cache[(m, ds, k)] = cells
                table.setdefault(m, {}).setdefault(ds, {})[f"k{k}"] = aggregate(cells)
    for ds in DATASETS:
        comps, extra = {}, {}
        for k in SHOTS:
            ref = cache.get((PRIMARY, ds, k))
            if ref is None:
                continue
            keys = sorted(ref)
            for m in SYSTEMS:
                if m == PRIMARY or (m, ds, k) not in cache:
                    continue
                other = cache[(m, ds, k)]
                for metric in METRICS:
                    a = [ref[x]["metrics"][metric] for x in keys]
                    b = [other[x]["metrics"][metric] for x in keys]
                    diff = np.asarray(b) - np.asarray(a)          # other minus primary
                    name = f"{m}|k{k}|{metric}"
                    comps[name] = (b, a)
                    lo, hi = bootstrap_median_ci(diff)
                    extra[name] = {"system": m, "k": k, "metric": metric, "n_pairs": len(keys),
                                   "median_diff_pts": 100 * float(np.median(diff)),
                                   "ci95_median_diff_pts": [100 * lo, 100 * hi], "rank_biserial": rank_biserial(diff),
                                   "primary_mean": 100 * float(np.mean(a)), "system_mean": 100 * float(np.mean(b)),
                                   "sensitivity_row": m in SENSITIVITY_METHODS}
        if not comps:
            continue
        fam = test_family(comps)
        for n, t in fam["tests"].items():
            t.update(extra[n])
        fam["n_tests"] = len(comps)
        families[ds] = fam
        n_sig = sum(t["reject_h0"] for t in fam["tests"].values())
        log.info(f"D1 {ds}: {len(comps)} secondary tests, {n_sig} rejected after Holm")
    res = {"description": "D1 descriptive benchmark (plan v5, Section 11.5); secondary paired comparisons vs the primary "
                          "system, one Holm family per dataset; difference = system minus primary, in points",
           "primary_system": PRIMARY, "systems": list(SYSTEMS), "sensitivity_systems": list(SENSITIVITY_METHODS),
           "datasets": list(DATASETS), "shots": list(SHOTS), "seeds": list(SEEDS), "metrics": list(METRICS),
           "unit": "(category, seed) pairs", "test": "two-sided Wilcoxon signed-rank, zero_method pratt; Holm per dataset",
           "table": table, "secondary_families": families, "missing": missing,
           "not_run_by_design": sorted(f"{m}|k{k}" for m, k in NOT_RUN_BY_DESIGN),
           "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    log.info(f"D1 written to {OUT.as_posix()}; {len(missing)} missing (system, dataset, K) cells")
    if not missing:
        record_task("4.1", "[DONE]",
                    evidence=(f"DPLM-AD ViT-B/14 run on the shared splits (660/660 units). D1 table: {len(SYSTEMS)} systems x "
                              "3 datasets x 4 K x 5 seeds, five metrics; secondary Holm family per dataset vs "
                              f"{PRIMARY} ({sum(f['n_tests'] for f in families.values())} tests)."),
                    files=["outputs/results/d1_benchmark.json", "outputs/results/baselines/dplmad_vitb14/",
                           "scripts/experiments/d1_benchmark.py"], log=log)


if __name__ == "__main__":
    main()
