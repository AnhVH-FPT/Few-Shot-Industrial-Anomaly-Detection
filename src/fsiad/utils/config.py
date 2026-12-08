"""YAML config loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import absolute


def load_config(path: str | Path) -> dict[str, Any]:
    with open(absolute(path), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
