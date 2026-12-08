"""Logging to logs/system/master.log (all pipelines) and optional per-run logs."""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from .paths import SYSTEM_LOGS

MASTER_LOG = SYSTEM_LOGS / "master.log"
_FMT = "%(asctime)sZ | %(levelname)-7s | %(name)s | %(message)s"


class _UTCFormatter(logging.Formatter):
    converter = time.gmtime


def get_logger(name: str, run_log: str | Path | None = None, level: int = logging.INFO, console: bool = True) -> logging.Logger:
    logger = logging.getLogger(name)
    if getattr(logger, "_fsiad_configured", False):
        return logger
    logger.setLevel(level)
    logger.propagate = False
    fmt = _UTCFormatter(_FMT, datefmt="%Y-%m-%dT%H:%M:%S")
    MASTER_LOG.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(MASTER_LOG, encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler(sys.stdout))
    if run_log is not None:
        Path(run_log).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(run_log, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        logger.addHandler(h)
    logger._fsiad_configured = True  # type: ignore[attr-defined]
    return logger
