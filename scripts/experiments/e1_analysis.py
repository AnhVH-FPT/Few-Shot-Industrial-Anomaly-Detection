"""Phase 4 / Step 4.2: aggregation of E1 (exploratory; plan v5, Section 11.5). Reads outputs/results/phase4/e1/.

For each configuration, dataset, K and variant: mean +/- std over seeds of the category-averaged I-AUROC, P-AUROC and
AUPRO; on the geometry subset G and on all categories. Paired differences (variant minus a) over (category, seed)
pairs with two-sided Wilcoxon (pratt) and Holm within each (configuration, dataset) block, labeled exploratory.

Output: outputs/results/phase4/e1_results.json
"""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.e1_runner import CONFIG_FOR, E1, VARIANTS
from fsiad.metrics.stats import bootstrap_median_ci, rank_biserial, test_family
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint

OUT = RESULTS / "phase4" / "e1_results.json"
SHOTS = (1, 2, 4, 8)
SEEDS = (42, 123, 456, 789, 2026)
METRICS = ("image_auroc", "pixel_auroc", "aupro")
G = {"mvtec_ad": ("screw", "metal_nut", "transistor", "cable"), "visa": ("pcb1", "pcb2", "pcb3", "pcb4"),
     "mpdd": ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")}


def main() -> None:
    log = get_logger("e1_analysis")
    table, fams = {}, {}
    for ds, cnames in CONFIG_FOR.items():
        cats = list(load_split(ds, 1, 42)["categories"])
        for cn in cnames:
            data = {(c, k, s): json.loads((E1 / cn / ds / f"k{k}" / f"seed{s}" / f"{c}.json").read_text(encoding="utf-8"))
                    for c in cats for k in SHOTS for s in SEEDS}
            blk = f"{cn}|{ds}"
            comps, extra = {}, {}
            for k in SHOTS:
                for subset, cs in (("all", cats), ("G", [c for c in cats if c in G[ds]])):
                    for v in VARIANTS:
                        per_seed = {m: [float(np.mean([data[(c, k, s)]["variants"][v][m] for c in cs])) for s in SEEDS]
                                    for m in METRICS}
                        table.setdefault(blk, {}).setdefault(f"k{k}", {}).setdefault(subset, {})[v] = {
                            "mean": {m: float(np.mean(x)) for m, x in per_seed.items()},
                            "std": {m: float(np.std(x, ddof=1)) for m, x in per_seed.items()}}
                for v in VARIANTS[1:]:
                    for m in ("image_auroc", "aupro"):
                        keys = [(c, s) for c in cats for s in SEEDS]
                        a = [data[(c, k, s)]["variants"]["a"][m] for c, s in keys]
                        b = [data[(c, k, s)]["variants"][v][m] for c, s in keys]
                        diff = np.asarray(b) - np.asarray(a)
                        n = f"k{k}|{v}|{m}"
                        comps[n] = (b, a)
                        lo, hi = bootstrap_median_ci(diff)
                        extra[n] = {"median_diff_pts": 100 * float(np.median(diff)), "ci95_pts": [100 * lo, 100 * hi],
                                    "mean_diff_pts": 100 * float(np.mean(diff)), "rank_biserial": rank_biserial(diff)}
            fam = test_family(comps)
            for n, t in fam["tests"].items():
                t.update(extra[n])
            fams[blk] = fam
            log.info(f"E1 {blk}: K=1 I-AUROC a {100 * table[blk]['k1']['all']['a']['mean']['image_auroc']:.1f}, "
                     f"e_gsel {100 * table[blk]['k1']['all']['e_gsel']['mean']['image_auroc']:.1f}, "
                     f"c_g1 {100 * table[blk]['k1']['all']['c_g1']['mean']['image_auroc']:.1f}")
    res = {"description": "E1, exploratory: P2 + P1 variants on the locked test sets (plan v5, Section 11.5); "
                          "differences = variant minus a; Holm per (configuration, dataset) block",
           "variant_b": "identical to a by construction", "table": table, "paired_vs_a": fams,
           "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    record_task("4.2", "[DONE]", evidence="E1 (exploratory): variants a, c (gamma 1 / selected), d, e (gamma 1 / selected) "
                "of P2 + P1 on MVTec AD, VisA, MPDD (both configurations), 4 K x 5 seeds; e1_results.json.",
                files=["outputs/results/phase4/e1_results.json", "outputs/results/phase4/e1/",
                       "src/fsiad/evaluation/e1_runner.py"], log=log)


if __name__ == "__main__":
    main()
