"""Task 5.12: alarm-threshold rules compared for four detectors and six transfers. EXPLORATORY (see fsiad.evaluation.threshold_study).

    python scripts/experiments/threshold_study.py --stage score --detectors all --auto-resume
    python scripts/experiments/threshold_study.py --stage analyze

Fixed before the first run. Transfers: MVTec AD -> VisA, VisA -> MVTec AD, and both sources -> MPDD and MVTec AD 2. Target levels
5, 10 and 20%. K in {2, 4, 8}, five seeds. For every rule, over the 15 (K, seed) pairs:
  mean FAR            mean over categories and pairs;
  level error         |mean FAR over categories - alpha|, averaged over pairs (the quantity of H6);
  category error      mean over categories of |FAR of the category - alpha|, averaged over pairs (what a single product sees);
  detection rate      share of anomalous images above the threshold.
Exploratory tests per detector: ``median_iqr`` against every other rule, category error averaged over the six transfers and three
levels, Wilcoxon (pratt) over the 15 pairs, Holm over the 8 comparisons. The pairs share categories and test images, so the
p-values describe the choice of supports only. Rules without source data give the same threshold for both sources.

Outputs: outputs/results/threshold_study/{units/, gate.json, summary.json}
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.threshold_study import DATASETS, DETECTORS, OUT, SEEDS, SHOTS, SOURCES, gate, run, unit_path
from fsiad.metrics.calibration import realized_far
from fsiad.metrics.stats import test_family
from fsiad.metrics.threshold_rules import SUPPORT_RULES, TRANSFER_RULES, pooled_quantile, support_threshold, transferred_threshold
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS

ALPHAS = (0.05, 0.10, 0.20)
TRANSFERS = [("mvtec_ad", "visa"), ("visa", "mvtec_ad"), ("mvtec_ad", "mpdd"), ("visa", "mpdd"), ("mvtec_ad", "mvtec_ad_2"), ("visa", "mvtec_ad_2")]
RULES = SUPPORT_RULES + TRANSFER_RULES
REF = "median_iqr"


def analyze(log) -> None:
    cats = {ds: list(load_split(ds, 2, SEEDS[0])["categories"]) for ds in DATASETS}
    pairs = [(k, s) for k in SHOTS for s in SEEDS]
    g = gate()
    atomic_write_json(OUT / "gate.json", g)
    log.info(f"gate: {g}")
    table, tests = {}, {}
    for det in DETECTORS:
        u = {(ds, k, s, c): read_json(unit_path(det, ds, k, s, c)) for ds in DATASETS for k, s in pairs for c in cats[ds]}
        cat_err = {r: np.zeros((len(pairs), len(TRANSFERS) * len(ALPHAS))) for r in RULES}
        col = 0
        for src, tgt in TRANSFERS:
            for a in ALPHAS:
                for r in RULES:
                    far, det_rate = np.zeros((len(pairs), len(cats[tgt]))), np.zeros((len(pairs), len(cats[tgt])))
                    for i, (k, s) in enumerate(pairs):
                        q = pooled_quantile(r, {c: (u[(src, k, s, c)]["ref"], u[(src, k, s, c)]["val"]) for c in cats[src]}, a) if r in TRANSFER_RULES else None
                        for j, c in enumerate(cats[tgt]):
                            x = u[(tgt, k, s, c)]
                            t = support_threshold(r, x["ref"], a) if q is None else transferred_threshold(r, q, x["ref"])
                            far[i, j], det_rate[i, j] = realized_far(x["normal"], t), realized_far(x["anomalous"], t)
                    cat_err[r][:, col] = np.abs(far - a).mean(1)
                    table[f"{det}|{src}|{tgt}|a{a}|{r}"] = {
                        "mean_far": float(far.mean()), "level_error": float(np.abs(far.mean(1) - a).mean()), "category_error": float(np.abs(far - a).mean()),
                        "detection_rate": float(det_rate.mean()),
                        "mean_far_by_k": {str(k): float(far[[i for i, p in enumerate(pairs) if p[0] == k]].mean()) for k in SHOTS},
                        "within_factor_2": bool(a / 2 <= far.mean() <= 2 * a)}
                col += 1
        m = {r: v.mean(1) for r, v in cat_err.items()}
        tests[det] = test_family({r: (m[r], m[REF]) for r in RULES if r != REF})          # positive difference: median_iqr has the smaller error
        log.info(f"{det}: mean category error (points) " + ", ".join(f"{r} {100 * v.mean():.1f}" for r, v in m.items()))
    cells = [(s, t, a) for s, t in TRANSFERS for a in ALPHAS]
    agg = {det: {r: {**{n: float(np.mean([table[f"{det}|{s}|{t}|a{a}|{r}"][n] for s, t, a in cells])) for n in ("level_error", "category_error", "detection_rate")},
                     "worst_level_deviation": float(max(abs(table[f"{det}|{s}|{t}|a{a}|{r}"]["mean_far"] - a) for s, t, a in cells)),
                     "n_within_factor_2": int(sum(table[f"{det}|{s}|{t}|a{a}|{r}"]["within_factor_2"] for s, t, a in cells)), "n_cells": len(cells)}
                 for r in RULES} for det in DETECTORS}
    atomic_write_json(OUT / "summary.json", {
        "status": "EXPLORATORY; designed after H3' and H6; changes no verdict", "aggregate": agg, "cells": table,
        "tests_category_error_vs_median_iqr": tests, "settings": {"shots": SHOTS, "seeds": SEEDS, "alphas": ALPHAS, "transfers": TRANSFERS, "sources": SOURCES},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("score", "analyze"), required=True)
    ap.add_argument("--detectors", nargs="+", default=["all"])
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("threshold_study", run_log=LOGS / "runs" / "threshold_study.log")
    if args.stage == "analyze":
        return analyze(log)
    for det in (DETECTORS if args.detectors == ["all"] else args.detectors):
        run(det, DATASETS, args.auto_resume, log)


if __name__ == "__main__":
    main()
