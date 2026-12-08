"""Phase 2 / Step 2.5: reproducibility gates (determinism <= 1e-6; AnomalyDINO published-protocol check).

Usage (from repository root):
    python scripts/qa/reproducibility_gates.py --gate published
    python scripts/qa/reproducibility_gates.py --gate determinism
    python scripts/qa/reproducibility_gates.py --gate all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run_baselines import build  # noqa: E402

from fsiad.evaluation.gates import determinism_gate, published_protocol_gate  # noqa: E402
from fsiad.reporting.checklist import record_task  # noqa: E402
from fsiad.utils.atomic_io import atomic_write_json, read_json  # noqa: E402
from fsiad.utils.logging_utils import get_logger  # noqa: E402
from fsiad.utils.paths import RESULTS  # noqa: E402
from fsiad.utils.seeding import environment_fingerprint  # noqa: E402

OUT = RESULTS / "reproducibility_gates.json"
# One unit per method, spread over datasets, K and seeds (fixed before any result was inspected).
DETERMINISM_UNITS = [
    ("anomalydino_vits14_agnostic", "mvtec_ad", "screw", 2, 123),
    ("anomalydino_vitb14_no_aug", "visa", "pcb1", 1, 42),
    ("subspacead_vitb14", "mvtec_ad", "metal_nut", 4, 456),
    ("patchcore_wrn50", "visa", "macaroni2", 8, 789),
    ("winclip_plus", "mvtec_ad", "transistor", 1, 2026),
    ("duoad_vitb14", "visa", "pcb2", 2, 123),
    ("anomalydino_vits14_agnostic", "mpdd", "tubes", 1, 42),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", choices=["published", "determinism", "all"], default="all")
    args = ap.parse_args()
    log = get_logger("repro_gates")
    res = read_json(OUT) or {}
    if args.gate in ("published", "all"):
        res["published_protocol"] = published_protocol_gate(lambda: build("anomalydino_vits14_agnostic", True), log)
        g = res["published_protocol"]
        log.info(f"published-protocol gate: measured {g['measured']['image_auroc']['mean']:.2f} vs reported "
                 f"{g['reference']['image_auroc_pct']} -> {'PASS' if g['passed'] else 'FAIL'}")
    if args.gate in ("determinism", "all"):
        res["determinism"] = determinism_gate(lambda n: build(n, True), DETERMINISM_UNITS, log)
        log.info(f"determinism gate: {'PASS' if res['determinism']['passed'] else 'FAIL'}")
    res["environment"] = environment_fingerprint()
    res["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(OUT, res)
    if "published_protocol" in res and "determinism" in res:
        ok = res["published_protocol"]["passed"] and res["determinism"]["passed"]
        p = res["published_protocol"]
        record_task("2.5", "[DONE]" if ok else "[IN PROGRESS]",
                    evidence=(f"Determinism: {len(res['determinism']['units'])} units re-run, max |diff| = "
                              f"{max(u['max_abs_diff'] for u in res['determinism']['units']):.1e} (tol 1e-6) -> "
                              f"{'PASS' if res['determinism']['passed'] else 'FAIL'}; published protocol AnomalyDINO-S 448 "
                              f"MVTec K=1: {p['measured']['image_auroc']['mean']:.2f} +/- {p['measured']['image_auroc']['std']:.2f} "
                              f"vs reported {p['reference']['image_auroc_pct']} (tol 1.0) -> {'PASS' if p['passed'] else 'FAIL'}."),
                    files=["outputs/results/reproducibility_gates.json", "src/fsiad/evaluation/gates.py"], log=log)


if __name__ == "__main__":
    main()
