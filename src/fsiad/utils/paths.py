"""Repository paths. Every module and script imports locations from here."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONFIGS = PROJECT_ROOT / "configs"
CONFIG_DATA = CONFIGS / "data"
CONFIG_EXPERIMENTS = CONFIGS / "experiments"

DATA = PROJECT_ROOT / "data"
DATA_ARCHIVES = DATA / "archives"
DATA_RAW = DATA / "raw"
DATA_PROCESSED = DATA / "processed"
MANIFESTS = DATA_PROCESSED / "manifests"
SPLITS = DATA / "splits"
WEIGHTS = DATA / "weights"
TORCH_HUB = WEIGHTS / "torch_hub"             # torch.hub directory (facebookresearch_dinov2_main/ + checkpoints/)

OUTPUTS = PROJECT_ROOT / "outputs"
RESULTS = OUTPUTS / "results"
FIGURES = OUTPUTS / "figures"
CHECKPOINTS = OUTPUTS / "checkpoints"
PAPER = OUTPUTS / "paper"                     # numbers, tables and figures of the article

LOGS = PROJECT_ROOT / "logs"
FROZEN_PLANS = PROJECT_ROOT / "study_plan" / "frozen_plans.json"


def rel(path: str | Path) -> str:
    """Return a forward-slash path relative to the repository root."""
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def absolute(relpath: str | Path) -> Path:
    """Resolve a repository-relative path (forward slashes allowed)."""
    p = Path(relpath)
    return p if p.is_absolute() else PROJECT_ROOT / p
