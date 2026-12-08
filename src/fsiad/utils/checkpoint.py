"""Resumable work ledger used by every long-running pipeline (--auto-resume)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

from .atomic_io import atomic_write_json, read_json


class ResumableState:
    """JSON ledger of completed work units, persisted atomically after each update.

    Usage::

        state = ResumableState("outputs/checkpoints/foo.state.json", resume=args.auto_resume)
        for unit in units:
            if state.is_done(unit):
                continue
            ...  # do work, write artifacts atomically
            state.mark_done(unit, info={...})
    """

    def __init__(self, path: str | Path, resume: bool = True, meta: dict[str, Any] | None = None):
        self.path = Path(path)
        existing = read_json(self.path) if resume else None
        if existing is None:
            self.data: dict[str, Any] = {"created": time.time(), "meta": meta or {}, "done": {}}
            self._flush()
        else:
            self.data = existing
            self.data.setdefault("done", {})

    def _flush(self) -> None:
        self.data["updated"] = time.time()
        atomic_write_json(self.path, self.data)

    def is_done(self, unit: str) -> bool:
        return unit in self.data["done"]

    def mark_done(self, unit: str, info: Any = None) -> None:
        self.data["done"][unit] = {"t": time.time(), "info": info}
        self._flush()

    def info(self, unit: str) -> Any:
        rec = self.data["done"].get(unit)
        return None if rec is None else rec.get("info")

    def pending(self, units: Iterable[str]) -> list[str]:
        return [u for u in units if not self.is_done(u)]

    def reset(self) -> None:
        self.data["done"] = {}
        self._flush()

    def __len__(self) -> int:
        return len(self.data["done"])
