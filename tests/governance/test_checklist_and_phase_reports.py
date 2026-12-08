"""Governance rules of CLAUDE.md §5: roadmap shape, phase gate, review content, and paper-ready phase reports."""
from __future__ import annotations

import re

import pytest
from docx import Document

from fsiad.reporting import checklist as ck
from fsiad.reporting.checklist_docx import EvidenceError, check_evidence
from fsiad.utils.paths import CHECKLIST_DOCX, PROJECT_ROOT, phase_dir


def test_roadmap_ends_with_paper_writing_and_every_phase_ends_with_report_and_review():
    d = ck.load_definition()
    ids = [p["id"] for p in d["phases"]]
    assert ids == list(range(len(ids)))
    assert "paper" in d["phases"][-1]["name"].lower()
    for p in d["phases"]:
        assert p["tasks"] and p["expected_outcomes"] and p["objective"]
        assert "review" in p["tasks"][-1]["title"].lower()


def test_gate_blocks_progress_without_previous_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(ck, "CHECKLIST_STATE", tmp_path / "state.json")
    monkeypatch.setattr(ck, "render_checklist", lambda: None)
    with pytest.raises(ck.PhaseGateError):
        ck.set_task("2.2", "[IN PROGRESS]", render=False)
    assert ck.record_task("2.2", "[DONE]", "evidence", render=False) is False   # deferred, not applied
    st = ck.load_state()
    assert "2.2" in st["deferred"] and "2.2" not in st["tasks"]
    with pytest.raises(ck.PhaseGateError):
        ck.approve_phase(1, "x", render=False)                                     # phase 0 not approved first


@pytest.mark.parametrize("phase", [0, 1])
def test_completed_phase_has_valid_review_and_paper_ready_report(phase):
    state = ck.load_state()
    rec = state["phases"].get(str(phase), {})
    if not rec.get("review"):
        pytest.skip(f"phase {phase} not reviewed yet")
    review = PROJECT_ROOT / rec["review"]
    assert ck.validate_review(review) == []
    assert re.search(r"\*\*Outcome:\*\*\s*(AS EXPECTED|PARTIALLY AS EXPECTED|NOT AS EXPECTED)", review.read_text(encoding="utf-8"))
    doc = Document(phase_dir(phase) / f"P{phase}_phase_report.docx")
    assert len(doc.inline_shapes) >= 1, "phase report must contain figures"
    assert len(doc.tables) >= 1, "phase report must contain tables"
    figs = list((PROJECT_ROOT / "outputs" / "figures" / f"phase{phase}").glob("*.pdf"))
    tabs = list((PROJECT_ROOT / "outputs" / "tables" / f"phase{phase}").glob("*.tex"))
    assert figs and tabs and all("\\toprule" in t.read_text(encoding="utf-8") for t in tabs)


def test_checklist_docx_lists_every_phase():
    txt = "\n".join(p.text for p in Document(CHECKLIST_DOCX).paragraphs)
    for p in ck.load_definition()["phases"]:
        assert f"Phase {p['id']} — {p['name']}" in txt


@pytest.mark.parametrize("phase", [0, 1])
def test_reviewed_phase_lists_proposals_in_register(phase):
    state = ck.load_state()
    rec = state["phases"].get(str(phase), {})
    if not rec.get("review"):
        pytest.skip(f"phase {phase} not reviewed yet")
    props = ck.parse_proposals(PROJECT_ROOT / rec["review"])
    assert props, "every phase review must propose open issues or improvements"
    for p in props:
        assert p["ID"].startswith(f"P{phase}-") and p["ID"] in state["proposals"]
        assert state["proposals"][p["ID"]]["status"] in ck.PROPOSAL_STATUSES


def test_proposal_table_is_validated(tmp_path):
    bad = tmp_path / "r.md"
    bad.write_text("## Open issues and improvement proposals\n\n| ID | Type | Issue or proposal | Benefit for the Q2 paper "
                   "| Priority | Target phase |\n|---|---|---|---|---|---|\n| X1 | Idea | a | b | Urgent | 2 |\n",
                   encoding="utf-8")
    with pytest.raises(ValueError):
        ck.parse_proposals(bad)


def test_checklist_content_covers_every_task_and_outcome():
    d, c = ck.load_definition(), ck.load_content()
    assert set(c["tasks"]) == {t["id"] for p in d["phases"] for t in p["tasks"]}
    for p in d["phases"]:
        assert len(c["outcome_audit"][p["id"]]) == len(p["expected_outcomes"])
        assert c["gates"][p["id"]] and c["backups"][p["id"]]
    for tid, rec in ck.load_state()["tasks"].items():
        if rec["status"] == "[DONE]":
            assert c["tasks"][tid].get("verdict") in c["assessments"], f"task {tid} is done but not assessed"


def test_done_task_without_evidence_file_blocks_rendering():
    with pytest.raises(EvidenceError):
        check_evidence({"9.9": {"status": "[DONE]", "files": ["outputs/results/does_not_exist.json"]}})
