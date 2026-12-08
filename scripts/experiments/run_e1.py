"""Phase 4 / Step 4.2: E1, the P2 + P1 variants on the locked test sets (exploratory; plan v5, Section 11.5).

Usage (from repository root):
    python scripts/experiments/run_e1.py --auto-resume
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from fsiad.evaluation.e1_runner import run
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["mvtec_ad", "visa", "mpdd"])
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--shots", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 456, 789, 2026])
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("e1", run_log=LOGS / "runs" / "e1.log")
    run(args.datasets, args.shots, args.seeds, args.auto_resume, log, args.categories)


if __name__ == "__main__":
    main()
