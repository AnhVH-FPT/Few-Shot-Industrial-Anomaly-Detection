"""Word layout of RESEARCH_CHECKLIST.docx (template supplied by the PI on 2026-12-07).

Portrait front matter (conventions, progress, stop criteria, objective assessment), one landscape table per phase with
its backup plans, then alternative directions, evidence files and the proposal register. The module only formats; the
content comes from phases.yaml, checklist_content.yaml and checklist_state.json through ``checklist.render_checklist``.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from ..utils.atomic_io import save_docx_atomic
from ..utils.paths import PROJECT_ROOT
from .docx_builder import ACCENT, _add_inline, _setup_styles, _shade

STATUS_LABEL = {"[PENDING]": "[ ] Not started", "[IN PROGRESS]": "[~] In progress", "[DONE]": "[x] Done",
                "[FAILED]": "[!] Failed", "[BLOCKED]": "[!] Blocked"}
TASK_HEAD = ["ID", "Task", "Purpose", "Target (KPI)", "Status", "Result", "Assessment", "Improvement / next step", "Verification"]
TASK_WIDTHS = [1.2, 3.8, 2.7, 3.3, 1.6, 5.0, 2.1, 3.0, 2.4]
BACKUP_HEAD = ["ID", "Trigger", "Backup plan", "Effect on claims or cost", "Triggered?"]


class EvidenceError(RuntimeError):
    """A task is marked done but one of its recorded evidence files does not exist."""


def check_evidence(tasks: dict) -> None:
    missing = [f"{tid}: {f}" for tid, rec in tasks.items() if rec.get("status") == "[DONE]"
               for f in rec.get("files") or [] if not any(PROJECT_ROOT.glob(f.rstrip("/")))]
    if missing:
        raise EvidenceError("checklist not rendered; tasks marked done without their evidence files: " + "; ".join(missing))


def _field(par, code: str) -> None:
    for kind, text in (("begin", None), (None, code), ("end", None)):
        run = par.add_run()
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def _row_flag(row, tag: str) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement(tag))


def _table(doc, head: list[str], rows: list[list[str]], widths_cm: list[float], size: float = 8) -> None:
    t = doc.add_table(rows=1 + len(rows), cols=len(head))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths_cm):
        t.columns[j].width = Cm(w)
    for i, values in enumerate([head, *rows]):
        row = t.rows[i]
        _row_flag(row, "w:cantSplit")
        if i == 0:
            _row_flag(row, "w:tblHeader")
        for j, (cell, text) in enumerate(zip(row.cells, values, strict=True)):
            cell.width = Cm(widths_cm[j])
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            _add_inline(par, str(text), None, size=size, bold=i == 0)
            if i == 0:
                _shade(cell, "1F3A5F")
                par.paragraph_format.keep_with_next = True
                for r in par.runs:
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif i % 2 == 0:
                _shade(cell, "EEF3F8")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _par(doc, text: str, style: str | None = None):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(3 if style else 6)
    _add_inline(p, text, None, size=10)
    return p


def _section(doc, landscape: bool):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    short, long = sorted((sec.page_width, sec.page_height))
    sec.page_width, sec.page_height = (long, short) if landscape else (short, long)
    sec.left_margin = sec.right_margin = Cm(1.4 if landscape else 2.2)


def _evidence_text(files: list[str]) -> str:
    """Exported figures and tables are listed per folder; everything else by path."""
    exported = Counter(str(Path(f).parent.as_posix()) for f in files if f.startswith(("outputs/figures/", "outputs/tables/")) and "*" not in f)
    plain = [f for f in files if "*" in f or not f.startswith(("outputs/figures/", "outputs/tables/"))]
    return ", ".join([f"`{f}`" for f in plain] + [f"`{d}/` ({n} files)" for d, n in exported.items()])


def build(definition: dict, content: dict, state: dict, phase_status, out: Path) -> Path:
    check_evidence(state["tasks"])
    deferred = state.get("deferred", {})
    reg = state.get("proposals", {})
    c = content

    def rec_of(tid: str) -> dict:
        return state["tasks"].get(tid) or deferred.get(tid) or {}

    doc = Document()
    _setup_styles(doc, 10)
    sec = doc.sections[0]
    foot = sec.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(foot, "PAGE")
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Research Plan and Experiment Checklist — Few-Shot Industrial Anomaly Detection")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(20), ACCENT
    p = doc.add_paragraph()
    _add_inline(p, "Live tracking of the study from data preparation to submission to a Q2 journal. The file is generated from "
                   "configs/research/phases.yaml, configs/research/checklist_content.yaml and logs/system/checklist_state.json; "
                   "do not edit it by hand. Generation stops if a task is marked done and its evidence files are missing. "
                   f"Binding plan: {definition['paper']['frozen_plan']}.", None, size=10)
    for run in p.runs:
        run.italic = True

    doc.add_heading("1. Conventions", 2)
    for x in c["conventions"]:
        _par(doc, x, "List Bullet")

    doc.add_heading("2. Progress overview", 2)
    rows = []
    for ph in definition["phases"]:
        st = [rec_of(t["id"]).get("status") for t in ph["tasks"]]
        ps = state["phases"].get(str(ph["id"]), {})
        appr = ps.get("pi_approval", {})
        rows.append([f"P{ph['id']}", ph["name"], f"{st.count('[DONE]')}/{len(st)}", str(st.count("[IN PROGRESS]")),
                     c["gates"][ph["id"]], ps.get("outcome", "—").capitalize(),
                     appr["utc"][:10] if appr.get("approved") else ("**Awaiting PI**" if ps.get("review") else "—")])
    _table(doc, ["Phase", "Content", "Done", "In prog.", "Gate (condition for the next phase)", "Review outcome", "PI approval"],
           rows, [1.2, 4.0, 1.1, 1.1, 5.2, 2.4, 2.2])
    for block in c["overall"].strip().split("\n\n"):
        _par(doc, " ".join(block.split()))
    _par(doc, f"**Working title:** {definition['paper']['working_title']} (to be replaced: it names the dropped method).")
    _par(doc, f"**Candidate journals:** {', '.join(definition['paper']['target_journals'])}.")

    doc.add_heading("2b. Stop criteria and full reassessment", 2)
    _par(doc, c["stop_intro"])
    _table(doc, ["ID", "Condition", "Triggered?"], c["stop_criteria"], [1.5, 8.7, 7.0])
    _par(doc, f"**Reassessment of {c['assessed_on']}:**")
    for x in c["reassessment"]:
        _par(doc, x, "List Number")

    doc.add_heading("2c. Have the objectives been reached?", 2)
    _par(doc, "**Expected outcomes.** Each outcome is quoted from the roadmap, which was written before the phase was closed.")
    rows = []
    for ph in definition["phases"]:
        for exp, (verdict, why) in zip(ph["expected_outcomes"], c["outcome_audit"][ph["id"]], strict=True):
            rows.append([f"P{ph['id']}", exp, verdict if verdict in ("Met", "Pending") else f"**{verdict}**", why])
    _table(doc, ["Phase", "Expected outcome", "Verdict", "Evidence"], rows, [1.2, 6.8, 1.7, 7.5])
    n = Counter(r[2].strip("*") for r in rows)
    _par(doc, "Summary: " + ", ".join(f"{v} {k.lower()}" for k, v in n.items()) + ". A met outcome means that the planned "
              "evidence exists, not that a hypothesis was supported. The scientific claims are reviewed next.")
    _par(doc, "**Claims.**")
    _table(doc, ["Claim", "Criterion", "Observed", "Verdict", "Consequence for the paper"], c["hypotheses"],
           [3.8, 3.4, 4.1, 1.9, 4.0])

    _section(doc, landscape=True)
    for i, ph in enumerate(definition["phases"]):
        pid = ph["id"]
        doc.add_heading(f"{i + 3}. Phase {pid} — {ph['name']}", 2)
        ps = state["phases"].get(str(pid), {})
        _par(doc, f"**Objective:** {ph['objective']} **Gate:** {c['gates'][pid]}")
        line = f"**Status:** {phase_status(ph, state).lower().replace('pi', 'PI')}."
        if ps.get("review"):
            line += f" **Review outcome:** {ps['outcome'].lower()} (`{ps['review']}`)."
            appr = ps.get("pi_approval", {})
            line += f" **PI approval:** {appr['utc'][:10]} — {appr['note']}" if appr.get("approved") else " **PI approval:** pending."
        _par(doc, line)
        rows = []
        for t in ph["tasks"]:
            x, rec = c["tasks"][t["id"]], rec_of(t["id"])
            status = rec.get("status", "[PENDING]")
            label = STATUS_LABEL[status] + (" (deferred)" if t["id"] in deferred and t["id"] not in state["tasks"] else "")
            done = status == "[DONE]"
            result = " ".join(s for s in (rec.get("evidence", ""), x.get("note", "")) if s) or "None yet"
            verdict = x.get("verdict", "Not assessed") if done else "Not assessed"
            if verdict in ("Does not meet", "Partly meets"):
                verdict = f"**{verdict}**"
            rows.append([t["id"] + (" ★" if x["star"] else ""), t["title"], x["purpose"], x["kpi"], label, result, verdict,
                         x.get("next", "—"), rec.get("verification") or "—"])
        _table(doc, TASK_HEAD, rows, TASK_WIDTHS, size=7.5)
        _par(doc, f"**Backup plans of Phase {pid}:**").paragraph_format.keep_with_next = True
        _table(doc, BACKUP_HEAD, c["backups"][pid], [1.5, 7.0, 7.4, 5.2, 4.0])

    k = len(definition["phases"]) + 3
    doc.add_heading(f"{k}. Alternative directions (all aim at Q2 and reuse existing results)", 2)
    _table(doc, ["Direction", "When", "Content", "Reuses", "Still needed / state"], c["directions"], [2.8, 4.0, 9.3, 2.6, 6.4])
    _par(doc, c["directions_note"])

    doc.add_heading("Appendix A. Open issues and improvement register", 2)
    n_open = sum(v["status"] in ("PROPOSED", "ACCEPTED BY PI") for v in reg.values())
    _par(doc, f"{len(reg)} entries, {n_open} open. PROPOSED → ACCEPTED BY PI / DECLINED BY PI → RESOLVED. Only the PI accepts or "
              "declines an entry.")
    order = {"High": 0, "Medium": 1, "Low": 2}
    rank = {"PROPOSED": 0, "ACCEPTED BY PI": 1, "RESOLVED": 2, "DECLINED BY PI": 3}
    rows = [[key, v["Type"], v["Issue or proposal"], v["Benefit for the Q2 paper"], v["Priority"], v["Target phase"],
             v["status"] + (f" — {v['note']}" if v.get("note") else "")]
            for key, v in sorted(reg.items(), key=lambda kv: (rank[kv[1]["status"]], order[kv[1]["Priority"]], kv[0]))]
    _table(doc, ["ID", "Type", "Issue or proposal", "Benefit for the Q2 paper", "Priority", "Target", "Status"], rows,
           [1.6, 2.0, 7.8, 5.0, 1.5, 1.8, 5.4], size=7.5)

    _section(doc, landscape=False)
    doc.add_heading("Appendix B. Evidence files of the completed tasks", 2)
    rows = [[t["id"], _evidence_text(rec_of(t["id"])["files"])] for ph in definition["phases"] for t in ph["tasks"]
            if rec_of(t["id"]).get("files")]
    _table(doc, ["ID", "Result or log files"], rows, [1.4, 15.8], size=7.5)
    return save_docx_atomic(doc, out)
