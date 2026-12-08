"""Single source of truth for repository paths (see CLAUDE.md §6).

Layout (top level):
    configs/   data/   src/   scripts/   tests/   research/   outputs/   logs/
Every module and script must import locations from here instead of hard-coding them.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# configs/
CONFIGS = PROJECT_ROOT / "configs"
CONFIG_DATA = CONFIGS / "data"              # paths.yaml, datasets.yaml, fewshot_protocol.yaml
CONFIG_LITERATURE = CONFIGS / "literature"  # literature.yaml
CONFIG_RESEARCH = CONFIGS / "research"      # phases.yaml (checklist definition)
CONFIG_EXPERIMENTS = CONFIGS / "experiments"  # selected/ hyper-parameter configs (Phase 3)

# data/
DATA = PROJECT_ROOT / "data"
DATA_ARCHIVES = DATA / "archives"
DATA_RAW = DATA / "raw"
DATA_PROCESSED = DATA / "processed"
MANIFESTS = DATA_PROCESSED / "manifests"
SPLITS = DATA / "splits"
WEIGHTS = DATA / "weights"                    # pretrained backbones shipped with the project folder
TORCH_HUB = WEIGHTS / "torch_hub"             # torch.hub directory (facebookresearch_dinov2_main/ + checkpoints/)

# research/  (everything that is read by people: literature, reports, paper)
RESEARCH = PROJECT_ROOT / "research"
LITERATURE = RESEARCH / "literature"
LIT_RAW = LITERATURE / "raw"
LIT_PROCESSED = LITERATURE / "processed"
LIT_FULLTEXT = LITERATURE / "fulltext"
LIT_CURATED = LITERATURE / "curated"
REPORTS = RESEARCH / "reports"
PAPER = RESEARCH / "paper"

PHASE_DIRS = {
    0: REPORTS / "phase0_data_foundation",
    1: REPORTS / "phase1_literature_and_design",
    2: REPORTS / "phase2_infrastructure_and_baselines",
    3: REPORTS / "phase3_method_and_go_no_go",
    4: REPORTS / "phase4_confirmatory_experiments",
    5: REPORTS / "phase5_paper_writing",
}

# outputs/  (machine-produced artifacts)
OUTPUTS = PROJECT_ROOT / "outputs"
RESULTS = OUTPUTS / "results"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
CHECKPOINTS = OUTPUTS / "checkpoints"
FEATURES = OUTPUTS / "features"

# logs/
LOGS = PROJECT_ROOT / "logs"
SYSTEM_LOGS = LOGS / "system"
CHECKLIST_STATE = SYSTEM_LOGS / "checklist_state.json"
FROZEN_PLANS = SYSTEM_LOGS / "frozen_plans.json"
CHECKLIST_DOCX = PROJECT_ROOT / "RESEARCH_CHECKLIST.docx"


def phase_dir(phase: int) -> Path:
    return PHASE_DIRS[phase]


def phase_src(phase: int) -> Path:
    """Markdown sources of a phase's reports (citation-checked)."""
    return PHASE_DIRS[phase] / "src"


def phase_figures(phase: int) -> Path:
    return FIGURES / f"phase{phase}"


def phase_tables(phase: int) -> Path:
    return TABLES / f"phase{phase}"


def rel(path: str | Path) -> str:
    """Return a forward-slash path relative to the repository root."""
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def absolute(relpath: str | Path) -> Path:
    """Resolve a repository-relative path (forward slashes allowed)."""
    p = Path(relpath)
    return p if p.is_absolute() else PROJECT_ROOT / p
