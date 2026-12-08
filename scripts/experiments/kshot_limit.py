"""Task 5.13 (PI request of 2026-12-07, "Run A, B, C"): what a threshold from K normal images can achieve. EXPLORATORY, CPU only.

    python scripts/experiments/kshot_limit.py

Uses the stored scores of task 5.12 and computes no new score. Definitions fixed before the first run of this script. The averages
of analysis A over K and targets had been seen in a scratch calculation, so A is not a blind test.

Averages over the six transfers of task 5.12, so MPDD and MVTec AD 2 count twice as targets. Five seeds, K in {2, 4, 8}, targets 5, 10, 20%.

A. Category error |FAR - alpha| of the t prediction limit, per detector, K and target, against
     (i) the exactly right threshold, where only the finite number of normal test images causes an error;
     (ii) ideal scores: supports and test images from one normal distribution, the same number of test images, 2,000 simulated studies
          with mean and 95% range. "Consistent" means that the observed value lies inside this range or below it.
   Also the true-FAR deviation of ideal scores for K = 2 to 128 without any test set. This is theory and not a measurement.
B. Per rule, detector, K and target: mean FAR, 90th percentile of the FAR and share of cases with FAR > 2 alpha, over all
   (transfer, category, seed) cases, and the mean detection rate.
C. ORACLE diagnostic with test labels. Per (transfer, K, seed): let f be the mean FAR of a rule over the categories. The oracle uses in
   every category the threshold with FAR f (interpolated ROC curve). Loss by the threshold = oracle detection - detection of the rule, at
   the same mean FAR. Remaining loss by the detector = 1 - oracle detection. Reported per target dataset as well.

Output: outputs/results/threshold_study/kshot_limit.json
"""
from __future__ import annotations

import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.threshold_study import DATASETS, DETECTORS, OUT, SEEDS, SHOTS, unit_path
from fsiad.metrics.calibration import realized_far
from fsiad.metrics.kshot_limit import detection_at_far, finite_test_error, ideal_study, true_far_of_t_limit
from fsiad.metrics.threshold_rules import TRANSFER_RULES, pooled_quantile, support_threshold, transferred_threshold
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS
from threshold_study import ALPHAS, RULES, TRANSFERS

REPS, CURVE_K = 2000, (2, 4, 8, 16, 32, 64, 128)


def main() -> None:
    log = get_logger("kshot_limit", run_log=LOGS / "runs" / "kshot_limit.log")
    rng = np.random.default_rng(2026)
    cats = {ds: list(load_split(ds, 2, SEEDS[0])["categories"]) for ds in DATASETS}
    A, B, C, check = {}, {}, {}, {}
    n_normal, weights = [], []
    for ds in DATASETS:
        for c in cats[ds]:
            n_normal.append(len(read_json(unit_path(next(iter(DETECTORS)), ds, 2, SEEDS[0], c))["normal"]))
            weights.append(sum(t == ds for _, t in TRANSFERS) / len(cats[ds]))
    ideal = {(k, a): ideal_study(k, a, n_normal, weights, len(SEEDS), REPS, rng) for k in SHOTS for a in ALPHAS}
    finite = {a: float(np.average([finite_test_error(a, n) for n in n_normal], weights=weights)) for a in ALPHAS}
    stored = read_json(OUT / "summary.json")["aggregate"]
    for det in DETECTORS:
        u = {(ds, k, s, c): read_json(unit_path(det, ds, k, s, c)) for ds in DATASETS for k in SHOTS for s in SEEDS for c in cats[ds]}
        err_all = {r: [] for r in RULES}
        for k in SHOTS:
            for a in ALPHAS:
                for r in RULES:
                    far_t, det_t, orc_t = [], [], []                                   # one (seeds, categories) array per transfer
                    for src, tgt in TRANSFERS:
                        far, dr, orc = (np.zeros((len(SEEDS), len(cats[tgt]))) for _ in range(3))
                        for i, s in enumerate(SEEDS):
                            q = pooled_quantile(r, {c: (u[(src, k, s, c)]["ref"], u[(src, k, s, c)]["val"]) for c in cats[src]}, a) if r in TRANSFER_RULES else None
                            for j, c in enumerate(cats[tgt]):
                                x = u[(tgt, k, s, c)]
                                t = support_threshold(r, x["ref"], a) if q is None else transferred_threshold(r, q, x["ref"])
                                far[i, j], dr[i, j] = realized_far(x["normal"], t), realized_far(x["anomalous"], t)
                            for j, c in enumerate(cats[tgt]):
                                x = u[(tgt, k, s, c)]
                                orc[i, j] = detection_at_far(x["normal"], x["anomalous"], float(far[i].mean()))
                        far_t.append(far), det_t.append(dr), orc_t.append(orc)
                    m = lambda z: float(np.mean([v.mean() for v in z]))  # noqa: E731
                    key, pool = f"{det}|k{k}|a{a}|{r}", np.concatenate([v.ravel() for v in far_t])
                    ce = float(np.mean([np.abs(v - a).mean() for v in far_t]))
                    err_all[r].append(ce)
                    B[key] = {"mean_far": m(far_t), "p90_far": float(np.percentile(pool, 90)), "share_above_2_alpha": float((pool > 2 * a + 1e-12).mean()),
                              "detection_rate": m(det_t), "category_error": ce}
                    C[key] = {"oracle_detection_same_far": m(orc_t), "loss_by_threshold": m(orc_t) - m(det_t), "loss_by_detector": 1 - m(orc_t),
                              "per_target": {t: {"mean_far": float(np.mean([f.mean() for f, (_, g) in zip(far_t, TRANSFERS) if g == t])),
                                                 "detection": float(np.mean([d.mean() for d, (_, g) in zip(det_t, TRANSFERS) if g == t])),
                                                 "oracle": float(np.mean([o.mean() for o, (_, g) in zip(orc_t, TRANSFERS) if g == t]))} for t in DATASETS}}
                    if r == "support_t":
                        lo, hi = np.percentile(ideal[(k, a)], [2.5, 97.5])
                        A[f"{det}|k{k}|a{a}"] = {"observed": ce, "finite_test_only": finite[a], "ideal_mean": float(ideal[(k, a)].mean()),
                                                 "ideal_range95": [float(lo), float(hi)], "consistent": bool(ce <= hi)}
        check[det] = max(abs(np.mean(v) - stored[det][r]["category_error"]) for r, v in err_all.items())
        log.info(f"{det}: largest difference to the stored category error {check[det]:.1e}")
    curve = {f"a{a}": {str(k): {"mean_abs_deviation": float(np.abs(p - a).mean()), "p90_true_far": float(np.percentile(p, 90))}
                       for k in CURVE_K for p in [true_far_of_t_limit(k, a, 400000, rng)]} for a in ALPHAS}
    atomic_write_json(OUT / "kshot_limit.json", {
        "status": "EXPLORATORY; stored scores only; changes no verdict; C is an oracle diagnostic", "A_observed_vs_ideal": A, "A_theory_curve": curve,
        "B_operating_table": B, "C_oracle": C, "check_vs_summary_max_abs_diff": check,
        "settings": {"reps": REPS, "seeds": SEEDS, "shots": SHOTS, "alphas": ALPHAS, "n_normal_per_category": n_normal, "rng_seed": 2026},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


if __name__ == "__main__":
    main()
