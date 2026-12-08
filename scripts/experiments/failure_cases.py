"""Phase 4 / Step 4.6: automatic failure-case selection and heat maps (see fsiad.evaluation.failure_cases).

Usage (from repository root):
    python scripts/experiments/failure_cases.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

from fsiad.evaluation.failure_cases import run
from fsiad.reporting.checklist import record_task
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import FIGURES


def main() -> None:
    log = get_logger("failure_cases")
    res = run(FIGURES / "phase4", log)
    sel = {ds: [c["category"] for c in v] for ds, v in res["datasets"].items()}
    record_task("4.6", "[DONE]", evidence=f"Automatic failure-case selection (largest K=1 I-AUROC deficit of the primary "
                f"system vs the best D1 core system): {sel}; heat maps of primary, foveated B* and 672-px maps.",
                files=["outputs/results/phase4/failure_cases.json", "outputs/figures/phase4/failure_cases_*.pdf",
                       "src/fsiad/evaluation/failure_cases.py"], log=log)


if __name__ == "__main__":
    main()
