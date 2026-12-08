"""Images, score maps and thresholds for the photo figure of the paper (see fsiad.evaluation.paper_qualitative)."""
from __future__ import annotations

import _bootstrap  # noqa: F401

from fsiad.evaluation.paper_qualitative import run
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS

if __name__ == "__main__":
    run(get_logger("paper_qualitative", run_log=LOGS / "runs" / "paper_qualitative.log"))
