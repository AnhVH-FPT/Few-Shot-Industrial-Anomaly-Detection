"""Render a restricted Markdown dialect into a formatted .docx (python-docx).

Supported: ``#``..``####`` headings, paragraphs, ``- `` bullets, ``1. `` numbered
items, pipe tables (first row = header), ``> `` callouts, ``---`` page break,
inline ``**bold**``, ``*italic*`` and ```code```. Citation keys written as
``[@key]`` or ``[@a; @b]`` are rendered as author-year labels from the verified
bibliography; unknown keys raise an error (Zero-Fabrication Policy).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from ..utils.atomic_io import save_docx_atomic

CITE_RE = re.compile(r"\[(@[^\]]+)\]")
INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


def cite_keys_in(text: str) -> list[str]:
    keys: list[str] = []
    for grp in CITE_RE.findall(text):
        keys += [k.strip().lstrip("@") for k in grp.split(";") if k.strip().startswith("@")]
    return keys


def _shade(cell, hex_fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _setup_styles(doc: Document, base_size: float = 11) -> None:
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(base_size)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for lvl, size in ((1, 16), (2, 13.5), (3, 12), (4, 11)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.name = "Calibri"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = ACCENT
        h.paragraph_format.space_before = Pt(14 if lvl <= 2 else 10)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
    t = doc.styles["Title"]
    t.font.name = "Calibri"
    t.font.size = Pt(22)
    t.font.color.rgb = ACCENT
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.0)


def _add_inline(par, text: str, cite_fmt: Callable[[list[str]], str] | None, size: float | None = None, bold: bool = False) -> None:
    if cite_fmt is not None:
        text = CITE_RE.sub(lambda m: cite_fmt([k.strip().lstrip("@") for k in m.group(1).split(";")]), text)
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        if bold:
            run.bold = True
        if size:
            run.font.size = Pt(size)


def _add_table(doc: Document, lines: list[str], cite_fmt, font_size: float) -> None:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            _add_inline(par, r[j] if j < len(r) else "", cite_fmt, size=font_size, bold=(i == 0))
            if i == 0:
                _shade(cell, "DCE6F0")
    doc.add_paragraph()


def render_markdown(md: str, out_path: str | Path, title: str | None = None, subtitle: str | None = None,
                    cite_fmt: Callable[[list[str]], str] | None = None, table_font: float = 8.5,
                    landscape: bool = False, base_dir: str | Path | None = None) -> Path:
    """Render restricted Markdown to .docx. ``![caption](path)`` inserts a numbered figure; image paths are
    resolved against the repository root (or ``base_dir`` when relative to it)."""
    from ..utils.paths import PROJECT_ROOT

    doc = Document()
    fig_counter = [0]
    _setup_styles(doc)
    if landscape:
        from docx.enum.section import WD_ORIENT

        sec = doc.sections[0]
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    if title:
        doc.add_paragraph(title, style="Title")
    if subtitle:
        p = doc.add_paragraph()
        r = p.add_run(subtitle)
        r.italic = True
        r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    lines = md.splitlines()
    i = 0
    para_buf: list[str] = []

    def flush_para():
        if para_buf:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_inline(p, " ".join(s.strip() for s in para_buf), cite_fmt)
            para_buf.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush_para()
            i += 1
            continue
        if s.startswith("|"):
            flush_para()
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i])
                i += 1
            _add_table(doc, tbl, cite_fmt, table_font)
            continue
        fm = re.match(r"^!\[(.*)\]\((.+)\)$", s)
        if fm:
            flush_para()
            img = Path(fm.group(2))
            if not img.is_absolute():
                cand = [PROJECT_ROOT / img] + ([Path(base_dir) / img] if base_dir else [])
                img = next((c for c in cand if c.exists()), cand[0])
            if not img.exists():
                raise FileNotFoundError(f"figure not found: {fm.group(2)}")
            sec = doc.sections[-1]
            width = sec.page_width - sec.left_margin - sec.right_margin
            pic = doc.add_paragraph()
            pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pic.paragraph_format.keep_with_next = True
            pic.add_run().add_picture(str(img), width=int(width * 0.92))
            fig_counter[0] += 1
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run(f"Figure {fig_counter[0]}. ")
            r.bold = True
            r.font.size = Pt(9.5)
            _add_inline(cap, fm.group(1), cite_fmt, size=9.5)
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush_para()
            h = doc.add_heading(level=len(m.group(1)))
            _add_inline(h, m.group(2), cite_fmt)
        elif s == "---":
            flush_para()
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif re.match(r"^[-*]\s+", s):
            flush_para()
            indent = len(ln) - len(ln.lstrip())
            p = doc.add_paragraph(style="List Bullet 2" if indent >= 2 else "List Bullet")
            _add_inline(p, re.sub(r"^[-*]\s+", "", s), cite_fmt)
        elif re.match(r"^\d+\.\s+", s):
            flush_para()
            p = doc.add_paragraph(style="List Number")
            _add_inline(p, re.sub(r"^\d+\.\s+", "", s), cite_fmt)
        elif s.startswith(">"):
            flush_para()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            _add_inline(p, s.lstrip("> "), cite_fmt)
            for r in p.runs:
                r.italic = True
                r.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
        else:
            para_buf.append(s)
        i += 1
    flush_para()
    return save_docx_atomic(doc, out_path)
