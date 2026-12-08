"""Phase 2 (exploratory): paired significance of the baseline comparison table.

For every dataset, K and metric, the strongest reference baseline (AnomalyDINO-B, agnostic) is compared with each
other baseline over (category, seed) pairs with the pre-registered machinery of fsiad.metrics.stats: two-sided
Wilcoxon signed-rank (zero_method "pratt"), Holm-Bonferroni within each (dataset, K, metric) family, bootstrap 95%
CI of the median paired difference (10,000 resamples, seed 2026) and rank-biserial r.

These tests describe the baselines only. They are not the pre-registered hypotheses H1-H5 (which involve the
proposed method) and inform no selection. Output: outputs/results/baselines/statistics.json.

Usage:  python scripts/experiments/baseline_statistics.py
"""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import BASELINE_RESULTS, result_path
from fsiad.metrics.stats import bootstrap_median_ci, rank_biserial, test_family
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from run_baselines import METHODS, SENSITIVITY_METHODS

REFERENCE = "anomalydino_vitb14_agnostic"
DATASETS = ("mvtec_ad", "visa", "mpdd")
SHOTS = (1, 2, 4, 8)
SEEDS = (42, 123, 456, 789, 2026)
METRICS = ("image_auroc", "aupro")


def paired(method: str, ds: str, k: int, metric: str) -> dict[tuple[str, int], float] | None:
    cats = list(load_split(ds, 1, 42)["categories"])
    out = {}
    for s in SEEDS:
        for c in cats:
            p = result_path(method, ds, k, s, c)
            if not p.exists():
                return None
            out[(c, s)] = json.loads(p.read_text(encoding="utf-8"))["metrics"][metric]
    return out


def main() -> None:
    log = get_logger("baseline_statistics")
    res = {"reference": REFERENCE, "unit": "(category, seed) pairs", "test": "two-sided Wilcoxon, pratt; Holm per family",
           "families": {}}
    for ds in DATASETS:
        for k in SHOTS:
            for metric in METRICS:
                ref = paired(REFERENCE, ds, k, metric)
                if ref is None:
                    continue
                comps, extra = {}, {}
                for m in METHODS + SENSITIVITY_METHODS:
                    if m == REFERENCE:
                        continue
                    other = paired(m, ds, k, metric)
                    if other is None:
                        continue
                    keys = sorted(ref)
                    a = [ref[x] for x in keys]
                    b = [other[x] for x in keys]
                    diff = np.asarray(a) - np.asarray(b)
                    comps[m] = (a, b)
                    lo, hi = bootstrap_median_ci(diff)
                    extra[m] = {"n_pairs": len(keys), "median_diff_pts": 100 * float(np.median(diff)),
                                "ci95_median_diff_pts": [100 * lo, 100 * hi], "rank_biserial": rank_biserial(diff),
                                "reference_mean": 100 * float(np.mean(a)), "other_mean": 100 * float(np.mean(b)),
                                "sensitivity_row": m in SENSITIVITY_METHODS}
                if not comps:
                    continue
                fam = test_family(comps)
                for m, t in fam["tests"].items():
                    t.update(extra[m])
                res["families"][f"{ds}|k{k}|{metric}"] = fam
                sig = [m for m, t in fam["tests"].items() if t["reject_h0"]]
                log.info(f"{ds} K={k} {metric}: {len(comps)} comparisons, {len(sig)} significant after Holm")
    res["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(BASELINE_RESULTS / "statistics.json", res)
    log.info(f"wrote {BASELINE_RESULTS / 'statistics.json'} ({len(res['families'])} families)")


if __name__ == "__main__":
    main()
