"""Phase 4 / Steps 4.3-4.4: locked-test pass of the primary system for the foveation (H2'), P4 (H3') and corruption
analyses (plan v5, Sections 11.4-11.5). See fsiad.evaluation.phase4_primary for what is computed.

Usage (from repository root):
    python scripts/experiments/run_phase4_primary.py --auto-resume
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from fsiad.evaluation.phase4_primary import run
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS

DATASETS = ("mvtec_ad", "visa", "mpdd")
SHOTS = (1, 2, 4, 8)
SEEDS = (42, 123, 456, 789, 2026)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--shots", nargs="*", type=int, default=list(SHOTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("phase4_primary", run_log=LOGS / "runs" / "phase4_primary.log")
    run(args.datasets, args.shots, args.seeds, args.auto_resume, log, args.categories)


if __name__ == "__main__":
    main()
