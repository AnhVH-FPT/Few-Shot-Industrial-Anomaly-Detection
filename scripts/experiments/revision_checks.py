"""Additional checks of stored scores, requested by an internal review of the manuscript. EXPLORATORY, CPU only, no new score.

    python scripts/experiments/revision_checks.py

1. Confirmatory test (H6), Criterion A: the support sets of one seed are nested over K, so the 20 (K, seed) pairs are not independent.
   Reported: number of pairs with a smaller error of the normalized score; the same after averaging each seed over K (5 draws);
   95% interval of the mean reduction when the eight products are resampled.
2. Confirmatory test, Criterion B per K: how many of the 24 (source, level, K) cells lie between half and twice the level.
3. Background mask: transfer to MVTec AD 2, where no product is masked, with the source quantile taken from all source products and
   from the unmasked ones only (AnomalyDINO, K = 2, 4, 8).
4. Reference value of the product error: a rule that never raises an alarm has FAR = 0 and therefore a product error of alpha.

Output: outputs/results/threshold_study/revision_checks.json. No verdict changes.
"""
from __future__ import annotations

import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.baselines.anomalydino import MASKING
from fsiad.data.splits import load_split
from fsiad.evaluation.threshold_study import OUT, SEEDS, SHOTS, unit_path
from fsiad.metrics.calibration import realized_far
from fsiad.metrics.h6 import ALPHAS, level_error, normalize_image
from fsiad.metrics.threshold_rules import pooled_quantile, transferred_threshold
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS

H6, DET, TGT, SOURCES, K_ALL, N_BOOT = RESULTS / "h6", "anomalydino_vitb14_agnostic", "mvtec_ad_2", ("mvtec_ad", "visa"), (1, 2, 4, 8), 10_000


def main() -> None:
    log = get_logger("revision_checks")
    cats = {ds: list(load_split(ds, 2, SEEDS[0])["categories"]) for ds in (*SOURCES, TGT)}
    thr = read_json(H6 / "thresholds.json")["thresholds"]
    stored = read_json(H6 / "h6_results.json")
    pairs = [(k, s) for k in K_ALL for s in SEEDS]
    units = {(k, s, c): read_json(H6 / "units" / f"k{k}" / f"seed{s}" / f"{c}.json") for k, s in pairs for c in cats[TGT]}
    far = {}
    for src in SOURCES:
        for a in ALPHAS:
            x = {n: np.zeros((len(pairs), len(cats[TGT]))) for n in ("raw", "norm")}
            for i, (k, s) in enumerate(pairs):
                t = thr[f"{src}|a{a}|k{k}|s{s}"]
                for j, c in enumerate(cats[TGT]):
                    u = units[(k, s, c)]
                    raw = u["image_scores_raw"]["primary_normal"]
                    x["raw"][i, j] = realized_far(raw, t["raw"])
                    x["norm"][i, j] = realized_far(normalize_image(raw, u["image_normalizer"]), t["norm"])
            far[(src, a)] = x
            for n in x:
                assert abs(x[n].mean() - stored["criterion_B_levels"][f"{src}|a{a}"][n]["mean_far"]) < 1e-12, "does not reproduce h6_results.json"

    rng = np.random.default_rng(2026)
    crit_a, in_range, out_cells = {}, 0, []
    for a in ALPHAS:
        def reduction(cols: np.ndarray) -> np.ndarray:
            w = {n: np.max([level_error(far[(src, a)][n][:, cols], a) for src in SOURCES], axis=0) for n in ("raw", "norm")}
            return w["raw"] - w["norm"]
        d = reduction(np.arange(len(cats[TGT])))
        by_draw = np.array([np.mean([d[i] for i, p in enumerate(pairs) if p[1] == s]) for s in SEEDS])
        boot = [reduction(rng.integers(0, len(cats[TGT]), len(cats[TGT]))).mean() for _ in range(N_BOOT)]
        crit_a[f"a{a}"] = {"n_pairs_improved": int((d > 0).sum()), "n_pairs": len(d), "n_draws_improved": int((by_draw > 0).sum()), "n_draws": len(by_draw),
                           "mean_reduction": float(d.mean()), "ci95_over_products": [float(np.quantile(boot, q)) for q in (0.025, 0.975)]}
        for src in SOURCES:
            for k in K_ALL:
                m = float(far[(src, a)]["norm"][[i for i, p in enumerate(pairs) if p[0] == k]].mean())
                ok = a / 2 <= m <= 2 * a
                in_range += ok
                if not ok:
                    out_cells.append({"source": src, "alpha": a, "k": k, "mean_far": m})

    mask = {}
    u = {(ds, k, s, c): read_json(unit_path(DET, ds, k, s, c)) for ds in (*SOURCES, TGT) for k in SHOTS for s in SEEDS for c in cats[ds]}
    for src in SOURCES:
        groups = {"all": cats[src], "unmasked": [c for c in cats[src] if not MASKING[src].get(c, False)]}
        for a in ALPHAS:
            for rule in ("raw", "median_iqr"):
                rec = {}
                for g, sel in groups.items():
                    if not sel:                                                        # every VisA product is masked in the official settings
                        rec[g] = {"n_source_products": 0, "mean_far": None}
                        continue
                    f = []
                    for k in SHOTS:
                        for s in SEEDS:
                            q = pooled_quantile(rule, {c: (u[(src, k, s, c)]["ref"], u[(src, k, s, c)]["val"]) for c in sel}, a)
                            f.append([realized_far(u[(TGT, k, s, c)]["normal"], transferred_threshold(rule, q, u[(TGT, k, s, c)]["ref"])) for c in cats[TGT]])
                    rec[g] = {"n_source_products": len(sel), "mean_far": float(np.mean(f))}
                mask[f"{src}|a{a}|{rule}"] = rec
    res = {"status": "EXPLORATORY; stored scores only; changes no verdict", "criterion_A": crit_a,
           "criterion_B_per_k": {"n_in_range": int(in_range), "n_cells": len(SOURCES) * len(ALPHAS) * len(K_ALL), "outside": out_cells},
           "mask_sensitivity": mask, "never_alarm_product_error": {**{f"a{a}": a for a in ALPHAS}, "mean": float(np.mean(ALPHAS))},
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT / "revision_checks.json", res)
    log.info(f"A {crit_a}")
    log.info(f"B {res['criterion_B_per_k']}")
    log.info(f"mask {mask}")


if __name__ == "__main__":
    main()
