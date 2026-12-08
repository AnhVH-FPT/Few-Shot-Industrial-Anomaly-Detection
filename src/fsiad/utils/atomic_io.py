"""Atomic file writes: write to <file>.tmp, fsync, then os.replace.

A crash at any point leaves either the previous complete file or the new
complete file on disk, never a truncated one.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

TMP_SUFFIX = ".tmp"


def _tmp_path(path: Path) -> Path:
    return path.with_name(path.name + TMP_SUFFIX)


def atomic_write(path: str | Path, writer: Callable[[Any], None], mode: str = "w", encoding: str | None = "utf-8") -> Path:
    """Call ``writer(fh)`` on a temporary handle, then atomically move it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    kwargs: dict[str, Any] = {"encoding": encoding, "newline": "\n"} if "b" not in mode else {}
    with open(tmp, mode, **kwargs) as fh:
        writer(fh)
        fh.flush()
        os.fsync(fh.fileno())
    _replace_with_retry(tmp, path)
    return path


def _replace_with_retry(src: Path, dst: Path, attempts: int = 50, delay_s: float = 0.05) -> None:
    """os.replace, retried on Windows sharing violations (a virus scanner or indexer briefly holding ``dst``)."""
    import time

    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay_s * (1 + i // 10))


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write(path, lambda fh: fh.write(text))


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    return atomic_write(path, lambda fh: fh.write(data), mode="wb", encoding=None)


def atomic_write_json(path: str | Path, obj: Any, indent: int = 2) -> Path:
    text = json.dumps(obj, indent=indent, ensure_ascii=False, default=str)
    return atomic_write_text(path, text + "\n")


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_save_torch(path: str | Path, obj: Any) -> Path:
    """Atomically save a torch object (tensor, state dict, memory bank)."""
    import torch  # local import keeps torch optional for data/literature tooling

    return atomic_write(path, lambda fh: torch.save(obj, fh), mode="wb", encoding=None)


def save_docx_atomic(document: Any, path: str | Path) -> Path:
    """Atomically save a python-docx Document."""
    return atomic_write(path, lambda fh: document.save(fh), mode="wb", encoding=None)


def cleanup_stale_tmp(directory: str | Path) -> int:
    """Delete orphaned ``*.tmp`` files left by an interrupted run. Returns the count removed."""
    n = 0
    for p in Path(directory).rglob(f"*{TMP_SUFFIX}"):
        try:
            p.unlink()
            n += 1
        except OSError:
            pass
    return n
