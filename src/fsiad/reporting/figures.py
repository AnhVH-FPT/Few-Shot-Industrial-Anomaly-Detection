"""Paper-ready figures and tables shared by all phase reports.

Figures: vector PDF + 300-DPI PNG, recessive axes, thin marks, legends for >= 2 series, palette
validated with the dataviz validator (categorical slots 1-3: blue, orange, aqua; ordinal ramp: one-hue
blue steps 250/450/650). Tables: CSV + LaTeX (booktabs) with a caption and label.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..utils.atomic_io import atomic_write, atomic_write_text  # noqa: E402

CAT = ["#2a78d6", "#eb6834", "#1baf7a"]          # validated categorical order (light surface)
ORDINAL_BLUE = ["#86b6ef", "#2a78d6", "#104281"]  # ordinal ramp, lightest step >= 2:1 on white
INK, INK_MUTED, GRID = "#1f2328", "#59636e", "#e3e6ea"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    })


def save_figure(fig, stem: Path) -> dict[str, str]:
    """Write <stem>.pdf (vector) and <stem>.png (300 DPI) atomically; returns both paths."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        p = stem.with_suffix("." + ext)
        atomic_write(p, lambda fh: fig.savefig(fh, format=ext, **kw), mode="wb", encoding=None)
        out[ext] = str(p)
    plt.close(fig)
    return out


def _tex_escape(s: str) -> str:
    rep = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$", "<": r"$<$", ">": r"$>$", "±": r"$\pm$",
           "≥": r"$\geq$", "≤": r"$\leq$", "†": r"$^\dagger$", "—": "--", "–": "--"}
    return "".join(rep.get(c, c) for c in str(s))


def write_table(rows: Sequence[Sequence], columns: Sequence[str], stem: Path, caption: str, label: str,
                align: str | None = None) -> dict[str, str]:
    """Write <stem>.csv and <stem>.tex (booktabs). Returns both paths."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    w.writerows(rows)
    atomic_write_text(stem.with_suffix(".csv"), buf.getvalue())
    align = align or ("l" + "r" * (len(columns) - 1))
    tex = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{_tex_escape(caption)}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(_tex_escape(c) for c in columns) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex_escape(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    atomic_write_text(stem.with_suffix(".tex"), "\n".join(tex))
    return {"csv": str(stem.with_suffix(".csv")), "tex": str(stem.with_suffix(".tex"))}


def md_table(rows: Sequence[Sequence], columns: Sequence[str]) -> str:
    out = ["| " + " | ".join(map(str, columns)) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)
