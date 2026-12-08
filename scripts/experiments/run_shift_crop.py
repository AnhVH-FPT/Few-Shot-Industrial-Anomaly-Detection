"""Task 5.9 (accepted proposal P4-3): camera-shift robustness without artificial borders. See fsiad.evaluation.shift_crop.

    python scripts/experiments/run_shift_crop.py --auto-resume

Output: outputs/results/phase4_followup/shift_crop/{units/, summary.json}. Descriptive; no hypothesis is tested.
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.phase4_primary import CORR_SHOTS
from fsiad.evaluation.shift_crop import CONDITIONS, MARGIN, OUT, run, unit_path
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS, RESULTS

DATASETS, SEEDS = ("mvtec_ad", "visa", "mpdd"), (42, 123, 456, 789, 2026)


def summarize(log) -> None:
    old = read_json(RESULTS / "phase4" / "corruption_summary.json")
    out = {}
    for ds in DATASETS:
        cats = list(load_split(ds, 1, 42)["categories"])
        for k in CORR_SHOTS:
            u = {(s, c): read_json(unit_path(ds, k, s, c)) for s in SEEDS for c in cats}
            if any(v is None for v in u.values()):
                raise SystemExit("units are incomplete; run again with --auto-resume")
            row = {}
            for m in ("image_auroc", "aupro"):
                x = {cond: 100 * np.array([[u[(s, c)]["conditions"][cond][m] for c in cats] for s in SEEDS]) for cond in CONDITIONS}
                diff = x["shifted"] - x["clean"]
                row[m] = {**{cond: {"mean": float(v.mean()), "std_over_seeds": float(v.mean(1).std(ddof=1))} for cond, v in x.items()},
                          "change": float(diff.mean()), "change_per_category": {c: float(diff[:, i].mean()) for i, c in enumerate(cats)},
                          "change_phase4_reflected_border": old[ds][f"k{k}"]["shift"][m] - old[ds][f"k{k}"]["clean"][m]}
            row["n_anomalous_dropped"] = int(sum(u[(42, c)]["n_anomalous_dropped"] for c in cats))
            row["n_anomalous_kept"] = int(sum(u[(42, c)]["n_anomalous"] for c in cats))
            out.setdefault(ds, {})[f"k{k}"] = row
            log.info(f"{ds} K={k}: I-AUROC change {row['image_auroc']['change']:+.2f} (reflected border "
                     f"{row['image_auroc']['change_phase4_reflected_border']:+.2f}), AUPRO change {row['aupro']['change']:+.2f}")
    atomic_write_json(OUT / "summary.json", {
        "status": "descriptive follow-up of accepted proposal P4-3; replaces the shift column of corruption_summary.json",
        "margin": MARGIN, "units": "percentage points; mean over seeds of category means", "results": out,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("shift_crop", run_log=LOGS / "runs" / "shift_crop.log")
    run(DATASETS, SEEDS, args.auto_resume, log)
    summarize(log)


if __name__ == "__main__":
    main()
