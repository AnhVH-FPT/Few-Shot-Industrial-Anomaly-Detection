"""Phase 4 / Step 4.4 (descriptive): corruption robustness of the primary system. Reads
outputs/results/phase4/{corruption,foveation}/ (the clean reference is B = 0 of the same run).
Output: outputs/results/phase4/corruption_summary.json (I-AUROC and AUPRO in %, mean over seeds of category means).
"""
from __future__ import annotations

import json

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.phase4_primary import CORR_SHOTS, CORRUPTIONS, PHASE4
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger

SEEDS = (42, 123, 456, 789, 2026)


def main() -> None:
    log = get_logger("corruption_analysis")
    out = {}
    for ds in ("mvtec_ad", "visa", "mpdd"):
        cats = list(load_split(ds, 1, 42)["categories"])
        for k in CORR_SHOTS:
            row = {}
            for cond in ("clean",) + CORRUPTIONS:
                per_seed = {"image_auroc": [], "aupro": []}
                for s in SEEDS:
                    vals = {"image_auroc": [], "aupro": []}
                    for c in cats:
                        if cond == "clean":
                            u = json.loads((PHASE4 / "foveation" / ds / f"k{k}" / f"seed{s}" / f"{c}.json").read_text("utf-8"))["foveated"]["0"]
                        else:
                            u = json.loads((PHASE4 / "corruption" / ds / f"k{k}" / f"seed{s}" / f"{c}.json").read_text("utf-8"))["corruptions"][cond]
                        for m in vals:
                            vals[m].append(u[m])
                    for m in vals:
                        per_seed[m].append(np.mean(vals[m]))
                row[cond] = {m: 100 * float(np.mean(v)) for m, v in per_seed.items()} | \
                            {f"{m}_std": 100 * float(np.std(v, ddof=1)) for m, v in per_seed.items()}
            out.setdefault(ds, {})[f"k{k}"] = row
            log.info(f"corruption {ds} K={k}: " + ", ".join(f"{c} {v['image_auroc']:.1f}/{v['aupro']:.1f}" for c, v in row.items()))
    atomic_write_json(PHASE4 / "corruption_summary.json", out)
    record_task("4.4", "[IN PROGRESS]", evidence="Corruption robustness (descriptive) summarized in corruption_summary.json.",
                files=["outputs/results/phase4/corruption_summary.json"], log=log)


if __name__ == "__main__":
    main()
