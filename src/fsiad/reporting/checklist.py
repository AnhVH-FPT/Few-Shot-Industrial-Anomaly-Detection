"""RESEARCH_CHECKLIST.docx: phase roadmap, task status, phase reviews and the PI approval gate.

Definition: configs/research/phases.yaml (phases, objectives, expected outcomes, tasks).
Content:    configs/research/checklist_content.yaml (purpose, target, assessment, backup plans, overall assessment).
Layout:     checklist_docx.py.
State:      logs/system/checklist_state.json (task status/evidence, phase review file, outcome, PI approval).

Rules enforced in code (CLAUDE.md §5):
* A task of phase N cannot be started or completed before phase N-1 is approved by the PI.
* A phase review must answer four questions: work completed, results versus expectations,
  alignment with the paper's direction, and linkage with the previous phase (plus a verdict).
* A phase review must also list open issues and improvement proposals aimed at the Q2 paper, in a table that is
  parsed into the issues-and-improvements register. Proposals are only accepted or declined by the PI.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import yaml

from ..utils.atomic_io import atomic_write_json, read_json
from ..utils.paths import CHECKLIST_DOCX, CHECKLIST_STATE, CONFIG_RESEARCH, PROJECT_ROOT, rel
from .checklist_docx import build

TASK_STATUSES = ("[PENDING]", "[IN PROGRESS]", "[DONE]", "[FAILED]", "[BLOCKED]")
OUTCOMES = ("AS EXPECTED", "PARTIALLY AS EXPECTED", "NOT AS EXPECTED")
REVIEW_SECTIONS = ("Work completed", "Results versus expectations", "Alignment with the paper's direction",
                   "Linkage with the previous phase", "Open issues and improvement proposals",
                   "Verdict and decision")
PROPOSAL_SECTION = "Open issues and improvement proposals"
PROPOSAL_COLUMNS = ("ID", "Type", "Issue or proposal", "Benefit for the Q2 paper", "Priority", "Target phase")
PROPOSAL_TYPES = ("Open issue", "Improvement")
PRIORITIES = ("High", "Medium", "Low")
PROPOSAL_STATUSES = ("PROPOSED", "ACCEPTED BY PI", "DECLINED BY PI", "RESOLVED")


class PhaseGateError(RuntimeError):
    """Raised when work on a phase is recorded before the previous phase is approved."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_definition() -> dict:
    with open(CONFIG_RESEARCH / "phases.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_state() -> dict:
    st = read_json(CHECKLIST_STATE, default=None) or {}
    if st.get("schema") != 2:
        st = {"schema": 2, "tasks": {}, "phases": {}}
    return st


def _phase_of(task_id: str) -> int:
    return int(task_id.split(".")[0])


def phase_status(phase: dict, state: dict) -> str:
    deferred = state.get("deferred", {})
    tasks = [(state["tasks"].get(t["id"]) or deferred.get(t["id"]) or {}).get("status", "[PENDING]") for t in phase["tasks"]]
    ph = state["phases"].get(str(phase["id"]), {})
    if all(s == "[PENDING]" for s in tasks):
        return "NOT STARTED"
    if not all(s == "[DONE]" for s in tasks):
        return "IN PROGRESS"
    if not ph.get("review"):
        return "COMPLETED - REVIEW PENDING"
    if not ph.get("pi_approval", {}).get("approved"):
        return "COMPLETED - AWAITING PI APPROVAL"
    return "COMPLETED - APPROVED BY PI"


def _check_gate(phase_id: int, state: dict, definition: dict) -> None:
    if phase_id == 0:
        return
    prev = str(phase_id - 1)
    if not state["phases"].get(prev, {}).get("pi_approval", {}).get("approved"):
        raise PhaseGateError(f"Phase {phase_id} cannot progress: Phase {prev} has not been approved by the PI.")


def set_task(task_id: str, status: str, evidence: str = "", files: list[str] | None = None,
             verification: str = "", render: bool = True) -> None:
    if status not in TASK_STATUSES:
        raise ValueError(status)
    definition, state = load_definition(), load_state()
    if task_id not in {t["id"] for p in definition["phases"] for t in p["tasks"]}:
        raise KeyError(f"unknown task {task_id}")
    if status != "[PENDING]":
        _check_gate(_phase_of(task_id), state, definition)
    rec = state["tasks"].get(task_id, {})
    rec.update({"status": status, "updated_utc": _now()})
    if evidence:
        rec["evidence"] = evidence
    if files is not None:
        rec["files"] = files
    if verification:
        rec["verification"] = verification
    state["tasks"][task_id] = rec
    atomic_write_json(CHECKLIST_STATE, state)
    if render:
        render_checklist()


def record_task(task_id: str, status: str, evidence: str = "", files: list[str] | None = None,
                verification: str = "", render: bool = True, log=None) -> bool:
    """Like set_task, but if the phase gate is closed the record is *deferred*: stored and shown as waiting for
    the PI's approval of the previous phase, and applied automatically when that approval is recorded.
    Returns True if applied, False if deferred."""
    try:
        set_task(task_id, status, evidence, files, verification, render)
        return True
    except PhaseGateError as e:
        state = load_state()
        state.setdefault("deferred", {})[task_id] = {"status": status, "evidence": evidence, "files": files,
                                                     "verification": verification, "deferred_utc": _now()}
        atomic_write_json(CHECKLIST_STATE, state)
        if log:
            log.warning(f"{e} Task {task_id} recorded as deferred.")
        if render:
            render_checklist()
        return False


def validate_review(path: Path) -> list[str]:
    """Return the required review sections missing from a review file."""
    txt = path.read_text(encoding="utf-8")
    heads = {h.strip().lower() for h in re.findall(r"^#+\s*(.+)$", txt, re.M)}
    return [s for s in REVIEW_SECTIONS if s.lower() not in heads]


def parse_proposals(path: Path) -> list[dict]:
    """Parse the proposal table of a review's 'Open issues and improvement proposals' section.

    Row IDs must be P<phase>-<n>; Type, Priority must take the allowed values. Raises ValueError otherwise.
    """
    txt = path.read_text(encoding="utf-8")
    m = re.search(rf"^#+\s*{re.escape(PROPOSAL_SECTION)}\s*$(.*?)(?=^#+\s|\Z)", txt, re.M | re.S | re.I)
    if not m:
        return []
    rows = [r.strip() for r in m.group(1).splitlines() if r.strip().startswith("|")]
    if len(rows) < 2:
        raise ValueError(f"{path}: section '{PROPOSAL_SECTION}' needs a table with columns {PROPOSAL_COLUMNS}")
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    if tuple(head) != PROPOSAL_COLUMNS:
        raise ValueError(f"{path}: proposal table columns {head} != {PROPOSAL_COLUMNS}")
    out = []
    for r in rows[2:]:
        cells = [c.strip() for c in r.strip("|").split("|")]
        rec = dict(zip(PROPOSAL_COLUMNS, cells))
        if not re.fullmatch(r"P\d+-\d+", rec["ID"]) or rec["Type"] not in PROPOSAL_TYPES \
                or rec["Priority"] not in PRIORITIES:
            raise ValueError(f"{path}: invalid proposal row {cells}")
        out.append(rec)
    return out


def set_proposal(proposal_id: str, status: str, note: str = "", render: bool = True) -> None:
    """Update a proposal's status. ACCEPTED/DECLINED BY PI only after the PI decides in chat (quote the PI)."""
    if status not in PROPOSAL_STATUSES:
        raise ValueError(status)
    state = load_state()
    if proposal_id not in state.get("proposals", {}):
        raise KeyError(proposal_id)
    state["proposals"][proposal_id].update({"status": status, "note": note, "updated_utc": _now()})
    atomic_write_json(CHECKLIST_STATE, state)
    if render:
        render_checklist()


def set_review(phase_id: int, review_file: str | Path, outcome: str, render: bool = True) -> None:
    if outcome not in OUTCOMES:
        raise ValueError(outcome)
    p = PROJECT_ROOT / review_file if not Path(review_file).is_absolute() else Path(review_file)
    missing = validate_review(p)
    if missing:
        raise ValueError(f"review {p} lacks sections: {missing}")
    proposals = parse_proposals(p)
    state = load_state()
    reg = state.setdefault("proposals", {})
    for rec in proposals:
        old = reg.get(rec["ID"], {})
        reg[rec["ID"]] = {**rec, "phase": phase_id, "status": old.get("status", "PROPOSED"),
                          "note": old.get("note", ""), "updated_utc": old.get("updated_utc", _now())}
    ph = state["phases"].setdefault(str(phase_id), {})
    ph.update({"review": rel(p), "outcome": outcome, "reviewed_utc": _now()})
    atomic_write_json(CHECKLIST_STATE, state)
    if render:
        render_checklist()


def approve_phase(phase_id: int, note: str, render: bool = True) -> None:
    """Record the PI's approval to close phase N and start phase N+1 (only the PI may trigger this)."""
    definition, state = load_definition(), load_state()
    if phase_id > 0 and not state["phases"].get(str(phase_id - 1), {}).get("pi_approval", {}).get("approved"):
        raise PhaseGateError(f"Approve Phase {phase_id - 1} before Phase {phase_id}.")
    phase = next(p for p in definition["phases"] if p["id"] == phase_id)
    status = phase_status(phase, state)
    if status not in ("COMPLETED - AWAITING PI APPROVAL", "COMPLETED - APPROVED BY PI"):
        raise PhaseGateError(f"Phase {phase_id} is '{status}'; it needs all tasks done and a review first.")
    state["phases"][str(phase_id)]["pi_approval"] = {"approved": True, "utc": _now(), "note": note}
    atomic_write_json(CHECKLIST_STATE, state)
    # apply records of the next phase that were deferred while the gate was closed
    for tid, rec in sorted(load_state().get("deferred", {}).items()):
        if _phase_of(tid) == phase_id + 1:
            set_task(tid, rec["status"], rec["evidence"], rec["files"], rec["verification"], render=False)
            st = load_state()
            st["deferred"].pop(tid, None)
            atomic_write_json(CHECKLIST_STATE, st)
    if render:
        render_checklist()


def load_content() -> dict:
    """Purpose, target, assessment and backup text of the checklist (configs/research/checklist_content.yaml)."""
    with open(CONFIG_RESEARCH / "checklist_content.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def render_checklist() -> Path:
    return build(load_definition(), load_content(), load_state(), phase_status, CHECKLIST_DOCX)
