"""Build the phase report P<N>_phase_report.docx with paper-ready figures and tables, embed the phase review,
and update RESEARCH_CHECKLIST.docx.

    python scripts/reporting/build_phase_report.py --phase 0 [--auto-resume]

Outputs per phase N:
  outputs/figures/phase<N>/*.pdf|png   (vector + 300 DPI)
  outputs/tables/phase<N>/*.csv|tex    (booktabs)
  research/reports/phase<N>_*/P<N>_phase_report.docx
The review (research/reports/phase<N>_*/src/P<N>_review.md) is written by the researcher after inspecting the
results; it must answer the four review questions (see fsiad.reporting.checklist.REVIEW_SECTIONS) and state
"**Outcome:** AS EXPECTED | PARTIALLY AS EXPECTED | NOT AS EXPECTED".
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from build_reports import build_one, sota_tables_md

from fsiad.data.audit import defect_size_stats
from fsiad.data.manifest import read_manifest
from fsiad.literature.bibtex import cited_keys, load_registry, make_cite_formatter
from fsiad.reporting.checklist import OUTCOMES, load_definition, record_task, set_review, validate_review
from fsiad.reporting.figures import CAT, ORDINAL_BLUE, apply_style, md_table, save_figure, write_table
from fsiad.utils.atomic_io import atomic_write_text, read_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import (CHECKPOINTS, CONFIG_DATA, LIT_CURATED, LIT_FULLTEXT, LIT_PROCESSED, MANIFESTS, REPORTS,
                               RESULTS, SPLITS, phase_dir, phase_figures, phase_src, phase_tables, rel)

import matplotlib.pyplot as plt  # noqa: E402  (style applied in apply_style)

BINS = (("<0.1%", 0.0, 0.001), ("0.1-1%", 0.001, 0.01), (">1%", 0.01, 2.0))


def _bin(f: float) -> str:
    return next(n for n, lo, hi in BINS if lo <= f < hi)


# ======================================================================================= Phase 0
def phase0(log, resume: bool) -> tuple[str, list[str]]:
    audit = read_json(RESULTS / "dataset_audit.json")
    ds_cfg = load_config(CONFIG_DATA / "datasets.yaml")
    proto = load_config(CONFIG_DATA / "fewshot_protocol.yaml")
    figs, tabs = phase_figures(0), phase_tables(0)
    sizes = {ds: defect_size_stats(read_manifest(MANIFESTS / f"{ds}.csv"), CHECKPOINTS / "data" / f"defect_sizes_{ds}.state.json",
                                   resume) for ds in ("mvtec_ad", "visa")}
    apply_style()
    names = {"mvtec_ad": "MVTec AD", "visa": "VisA"}

    # ---- Figure 1: dataset composition
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw={"width_ratios": [15, 12]})
    for ax, ds in zip(axes, ("mvtec_ad", "visa")):
        a = audit["audits"][ds]
        cats = list(a)
        tr = np.array([a[c]["train_normal"] for c in cats]); tn = np.array([a[c]["test_normal"] for c in cats])
        ta = np.array([a[c]["test_anomalous"] for c in cats])
        y = np.arange(len(cats))[::-1]
        for left, val, col, lab in ((0, tr, CAT[0], "train normal"), (tr, tn, CAT[1], "test normal"),
                                    (tr + tn, ta, CAT[2], "test anomalous")):
            ax.barh(y, val, left=left, color=col, edgecolor="white", linewidth=1.0, height=0.72, label=lab)
        ax.set_yticks(y, cats)
        ax.set_xlabel("images")
        ax.set_title(names[ds], loc="left")
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.12), ncol=3)
    f1 = save_figure(fig, figs / "fig_p0_dataset_composition")

    # ---- Figure 2: total defect area per anomalous image (log scale) with P3 bin edges
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"width_ratios": [1, 1]})
    rng = np.random.default_rng(0)
    for ax, ds in zip(axes, ("mvtec_ad", "visa")):
        cats = sorted(sizes[ds])
        for i, c in enumerate(cats[::-1]):
            v = np.array([im["total_frac"] for im in sizes[ds][c]["images"]]) * 100
            ax.scatter(v, i + rng.uniform(-0.18, 0.18, v.size), s=6, color=CAT[0], alpha=0.55, linewidths=0)
            ax.plot([np.median(v)] * 2, [i - 0.32, i + 0.32], color="#1f2328", lw=1.6)
        ax.set_yticks(range(len(cats)), cats[::-1])
        ax.set_xscale("log")
        for edge in (0.1, 1.0):
            ax.axvline(edge, color="#59636e", lw=0.9, ls="--")
        ax.set_title(names[ds], loc="left")
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.5)
    fig.supxlabel("total defect area per anomalous image (% of image area, log scale)", fontsize=8.5, y=0.0)
    axes[1].text(0.1, 1.01, "0.1%", transform=axes[1].get_xaxis_transform(), ha="center", fontsize=7, color="#59636e")
    axes[1].text(1.0, 1.01, "1%", transform=axes[1].get_xaxis_transform(), ha="center", fontsize=7, color="#59636e")
    f2 = save_figure(fig, figs / "fig_p0_defect_area_distribution")

    # ---- Figure 3: region-size bin composition (P3 bins), 100% stacked
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw={"width_ratios": [15, 12]})
    bin_rows = []
    for ax, ds in zip(axes, ("mvtec_ad", "visa")):
        cats = sorted(sizes[ds])
        counts = np.array([[sum(_bin(f) == b for im in sizes[ds][c]["images"] for f in im["region_fracs"]) for b, _, _ in BINS]
                           for c in cats], float)
        for c, cnt in zip(cats, counts):
            imgs = sizes[ds][c]["images"]
            ib = Counter(_bin(im["total_frac"]) for im in imgs)
            bin_rows.append([names[ds], c, *[int(x) for x in cnt], int(cnt.sum()), *[ib.get(b, 0) for b, _, _ in BINS], len(imgs)])
        share = counts / counts.sum(axis=1, keepdims=True) * 100
        y = np.arange(len(cats))[::-1]
        left = np.zeros(len(cats))
        for j, (b, _, _) in enumerate(BINS):
            ax.barh(y, share[:, j], left=left, color=ORDINAL_BLUE[j], edgecolor="white", linewidth=1.0, height=0.72,
                    label=f"region area {b} of image")
            left += share[:, j]
        ax.set_yticks(y, cats)
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of ground-truth regions (%)")
        ax.set_title(names[ds], loc="left")
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.5)
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.3, -0.12), ncol=3)
    f3 = save_figure(fig, figs / "fig_p0_region_size_bins")

    # ---- Tables
    t1_rows = []
    for ds in ("mvtec_ad", "visa"):
        for c, a in audit["audits"][ds].items():
            t1_rows.append([names[ds], c, a["group"], a["train_normal"], a["test_normal"], a["test_anomalous"],
                            len(a["defect_types"]), next(iter(a["image_sizes"])), f"{a['mask_area_pct']['median']:.2f}"])
    t1_cols = ["Dataset", "Category", "Group", "Train normal", "Test normal", "Test anomalous", "Defect labels",
               "Resolution (W x H)", "Median defect area (%)"]
    t1 = write_table(t1_rows, t1_cols, tabs / "tab_p0_dataset_summary",
                     "Dataset summary after organization and audit (observed counts).", "tab:dataset_summary")
    t2_cols = ["Dataset", "Category", "Regions <0.1%", "Regions 0.1-1%", "Regions >1%", "Regions total",
               "Images <0.1%", "Images 0.1-1%", "Images >1%", "Anomalous images"]
    t2 = write_table(bin_rows, t2_cols, tabs / "tab_p0_size_bins",
                     "Ground-truth regions and anomalous images per pre-registered defect-size bin (area fraction of image).",
                     "tab:size_bins")
    tot = {}
    for r in bin_rows:
        d = tot.setdefault(r[0], np.zeros(8, int))
        d += np.array(r[2:], int)
    t3_rows = [[d, *v.tolist()] for d, v in tot.items()]
    t3 = write_table(t3_rows, ["Dataset"] + t2_cols[2:], tabs / "tab_p0_size_bins_totals",
                     "Totals per dataset of the defect-size bins.", "tab:size_bins_totals")
    n_files = len(read_json(SPLITS / "index.json")["files"])
    t4_rows = [["Shots K", ", ".join(map(str, proto["shots"]))], ["Seeds", ", ".join(map(str, proto["seeds"]))],
               ["Support source", "official training normals, nested K=1 within 2 within 4 within 8"],
               ["val_normal pool", f"{proto['val_normal_size']} images per (category, seed), disjoint from supports"],
               ["Split files", f"{n_files} (2 datasets x 4 K x 5 seeds), SHA-256 bound to manifests"],
               ["Test sets", "locked; read only by the final evaluation entry point"]]
    t4 = write_table(t4_rows, ["Protocol element", "Value"], tabs / "tab_p0_fewshot_protocol",
                     "Fixed few-shot protocol shared by all methods.", "tab:fewshot_protocol", align="ll")

    v_tot = tot["VisA"]; m_tot = tot["MVTec AD"]
    md = [f"# 1. Phase summary", "",
          "**Objective.** Build a crash-proof, reproducible code base and a verified, leak-free data foundation for "
          "few-shot anomaly detection on MVTec AD and VisA.", "",
          "**Deliverables.** Unified manifests and an MVTec-style view of VisA (`data/processed/`), the integrity audit "
          "(`00_dataset_audit.docx`, `outputs/results/dataset_audit.json`), 40 fixed nested split files (`data/splits/`), "
          "and the project infrastructure (atomic I/O, resumable ledgers, logging; `src/fsiad/utils/`).", "",
          "# 2. Key results", "",
          "**Table 1. Dataset summary after organization and audit** (`outputs/tables/phase0/tab_p0_dataset_summary.tex`).", "",
          md_table(t1_rows, t1_cols), "",
          f"![Composition of MVTec AD and VisA after organization (observed image counts per category and split).]({rel(f1['png'])})", "",
          f"![Total defect area per anomalous test image (log scale); black ticks are category medians; dashed lines mark the pre-registered P3 bin edges at 0.1% and 1% of the image area.]({rel(f2['png'])})", "",
          f"![Share of ground-truth regions (8-connected components) per pre-registered size bin. These are the units of the P3 stratified AUPRO and P-AUROC.]({rel(f3['png'])})", "",
          "**Table 2. Defect-size bins, totals per dataset** (`tab_p0_size_bins_totals.tex`; per category in `tab_p0_size_bins.tex`).", "",
          md_table(t3_rows, ["Dataset"] + t2_cols[2:]), "",
          f"Across VisA, {v_tot[0]} of {v_tot[3]} ground-truth regions ({100 * v_tot[0] / v_tot[3]:.1f}%) cover less than 0.1% of the "
          f"image and {v_tot[1]} ({100 * v_tot[1] / v_tot[3]:.1f}%) cover 0.1–1%; for MVTec AD the corresponding shares are "
          f"{100 * m_tot[0] / m_tot[3]:.1f}% and {100 * m_tot[1] / m_tot[3]:.1f}%. These shares size the P3 analysis: the "
          "< 0.1% bin is well populated on VisA and sparse on MVTec AD, so H2 conclusions for that bin rest mainly on VisA.", "",
          "**Table 3. Fixed few-shot protocol** (`tab_p0_fewshot_protocol.tex`).", "", md_table(t4_rows, ["Protocol element", "Value"]), "",
          "# 3. Artifacts reusable in the paper", ""]
    for a in (f1, f2, f3):
        md.append(f"- Figure: `{rel(a['pdf'])}` (vector) and `{rel(a['png'])}` (300 DPI)")
    for a in (t1, t2, t3, t4):
        md.append(f"- Table: `{rel(a['tex'])}` (booktabs) and `{rel(a['csv'])}`")
    files = [rel(x) for a in (f1, f2, f3) for x in a.values()] + [rel(x) for a in (t1, t2, t3, t4) for x in a.values()]
    return "\n".join(md), files


# ======================================================================================= Phase 1
def phase1(log, resume: bool) -> tuple[str, list[str]]:
    hs, ds = read_json(LIT_PROCESSED / "harvest_stats.json"), read_json(LIT_PROCESSED / "dedup_stats.json")
    raw = read_json(LIT_PROCESSED / "raw_records.json")
    rel_works = read_json(LIT_PROCESSED / "works_relevant.json")
    seeds = read_json(LIT_PROCESSED / "seed_verification.json")
    reg = read_json(LIT_CURATED / "citation_registry.json")
    cited = cited_keys(sorted(REPORTS.rglob("*.md")))
    n_ft = len(list(LIT_FULLTEXT.glob("*.pages.json")))
    ext = read_json(LIT_CURATED / "extracted_results.json")["entries"]
    h2k = read_json(LIT_CURATED / "handle_to_key.json")
    figs, tabs = phase_figures(1), phase_tables(1)
    apply_style()

    # ---- Figure 1: evidence funnel
    years = Counter(w["year"] for w in rel_works if w["year"])
    stages = [("raw records (6 APIs + seed lookups)", ds["input_records"]), ("unique works (3-tier dedup)", ds["unique_works"]),
              ("relevant works", ds["relevant"]), ("relevant, 2024-2026", sum(years.get(y, 0) for y in (2024, 2025, 2026))),
              ("verified citation registry", len(reg)), ("cited in reports", len(cited)), ("full texts mined", n_ft)]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    y = np.arange(len(stages))[::-1]
    ax.barh(y, [v for _, v in stages], color=CAT[0], height=0.62)
    for yi, (_, v) in zip(y, stages):
        ax.text(v * 1.08, yi, f"{v:,}", va="center", fontsize=7.5)
    ax.set_yticks(y, [s for s, _ in stages])
    ax.set_xscale("log")
    ax.set_xlim(5, max(v for _, v in stages) * 4)
    ax.set_xlabel("count (log scale)")
    ax.grid(axis="y", visible=False)
    f1 = save_figure(fig, figs / "fig_p1_evidence_funnel")

    # ---- Figure 2: records by source and relevant works by year
    per_src = Counter(r["source"] for r in raw)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [3, 2]})
    srcs = sorted(per_src, key=per_src.get)
    axes[0].barh(range(len(srcs)), [per_src[s] for s in srcs], color=CAT[0], height=0.62)
    axes[0].set_yticks(range(len(srcs)), [s.replace("_", " ") for s in srcs])
    axes[0].set_xlabel("raw records"); axes[0].set_title("Records by source", loc="left"); axes[0].grid(axis="y", visible=False)
    yy = [2024, 2025, 2026]
    axes[1].bar([str(v) for v in yy], [years.get(v, 0) for v in yy], color=CAT[0], width=0.6)
    for i, v in enumerate(yy):
        axes[1].text(i, years.get(v, 0), f"{years.get(v, 0)}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_ylabel("relevant works"); axes[1].set_title("Relevant works by year", loc="left"); axes[1].grid(axis="x", visible=False)
    f2 = save_figure(fig, figs / "fig_p1_sources_and_years")

    # ---- Figure 3: reported 1-shot I-AUROC (MVTec AD vs VisA)
    pts = {}
    for e in ext:
        if "metrics_pct" in e and e["k_shot"] == 1 and e["method"] in ("PatchCore†", "WinCLIP+", "APRIL-GAN", "AnomalyDINO-S (672)"):
            pts.setdefault(e["method"].replace("†", ""), {})[e["dataset"]] = (e["metrics_pct"]["image_auroc"]["mean"], e["cite_key"])
        if "metrics_pct_nested" in e and e["row_label"] == "1":
            name = {"subspacead": "SubspaceAD", "visionad": "VisionAD", "flownomaly": "Flownomaly", "foundad": "FoundAD"}.get(e["cite_key"])
            if name:
                for dsn in ("mvtec_ad", "visa"):
                    pts.setdefault(name, {})[dsn] = (e["metrics_pct_nested"][dsn]["1"]["image_auroc"]["mean"], h2k[e["cite_key"]])
    order = sorted(pts, key=lambda m: pts[m]["visa"][0])
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    y = np.arange(len(order))
    for j, (dsn, lab) in enumerate((("mvtec_ad", "MVTec AD"), ("visa", "VisA"))):
        ax.scatter([pts[m][dsn][0] for m in order], y, s=34, color=CAT[j], label=lab, zorder=3, edgecolors="white", linewidths=1.2)
    for yi, m in zip(y, order):
        ax.plot([pts[m]["visa"][0], pts[m]["mvtec_ad"][0]], [yi, yi], color="#c3c8ce", lw=1.2, zorder=1)
    ax.set_yticks(y, order)
    ax.set_xlabel("reported 1-shot image AUROC (%) — heterogeneous protocols, not directly comparable")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    f3 = save_figure(fig, figs / "fig_p1_reported_sota_1shot")

    # ---- Tables
    plog = hs.get("page_log", [])
    stop = {src: Counter(e["stop"] for e in plog if e["source"] == src) for src in hs["per_source"]}
    t1_cols = ["Source", "Queries answered", "Raw records", "Exhausted", "Stopped: no relevant", "Capped"]
    t1_rows = []
    for s_, st in hs["per_source"].items():
        if s_ == "semantic_scholar":
            t1_rows.append([s_, f"{st['ok'] + st['cached']} (cache only)", per_src.get(s_, 0), "-", "-", "-"])
        elif s_ in hs.get("degraded_sources", {}):
            fb = hs.get("fallback_to_v1_cache", {}).get(s_, 0)
            t1_rows.append([s_, f"{fb + stop[s_]['source_failed']}/{hs['queries']} (paging failed; first page only)",
                            per_src.get(s_, 0), "-", "-", f"{hs['queries']} (first page)"])
        elif stop[s_]:
            t1_rows.append([s_, f"{sum(e['source'] == s_ for e in plog)}/{hs['queries']}", per_src.get(s_, 0),
                            stop[s_]["exhausted"], stop[s_]["no_relevant_on_page"], stop[s_]["cap"]])
        else:
            t1_rows.append([s_, f"{hs['queries'] - hs['errors'].get(s_, 0)}/{hs['queries']}", per_src.get(s_, 0), "single page", "-", "-"])
    t1 = write_table(t1_rows, t1_cols, tabs / "tab_p1_harvest_sources",
                     "Multi-source harvest coverage with paginated retrieval (v2). A query stops when the API is exhausted, "
                     "when a full page contains no relevant record, or at the cap of "
                     f"{hs.get('pagination', {}).get('max_records_per_query', '-')} records. Semantic Scholar was excluded "
                     "from live querying by PI decision (cached responses only).", "tab:harvest_sources")
    t2_rows = [[m, f"{pts[m]['mvtec_ad'][0]:.1f}", f"{pts[m]['visa'][0]:.1f}", pts[m]["visa"][1]] for m in order[::-1]]
    t2 = write_table(t2_rows, ["Method", "MVTec AD 1-shot I-AUROC", "VisA 1-shot I-AUROC", "Source key"],
                     tabs / "tab_p1_reported_sota_1shot",
                     "Reported 1-shot image AUROC transcribed from full texts (protocols differ).", "tab:reported_sota")
    hyp = [["H1", "I-AUROC of full model vs AnomalyDINO (same backbone) on the geometry subset, each K and dataset", "primary, 8 tests"],
           ["H2", "Bin-wise AUPRO and P-AUROC for regions <0.1% and 0.1-1%; foveated vs full-resolution at matched latency", "P3 axis"],
           ["H3", "Cross-category FAR spread (normalized vs raw); realized false-alarm area <= 1.5 x target in >= 80% of cells, K >= 2", "P4 axis"],
           ["H4", "Peak VRAM < 4 GB (ViT-B/14, 448 px, K = 8); latency <= 250 ms/image (ViT-S/B, 448 px)", "edge GPU"],
           ["H5", "(c) > (b) on geometry subset; (d) > (a) on VisA; (b) approx. (a)", "ablation"]]
    t3 = write_table(hyp, ["Hypothesis", "Endpoint", "Role"], tabs / "tab_p1_hypotheses",
                     "Pre-registered hypotheses (frozen plan v1).", "tab:hypotheses", align="lll")
    gng = [["Data", "val_normal + synthetic geometric anomalies (displacement, rotation), geometry categories, K in {1, 2}"],
           ["GO criterion 1", "(c) beats (a): Holm-adjusted p < 0.05 on both datasets for K = 1 and K = 2"],
           ["GO criterion 2", "median paired improvement >= +1.0 AUROC point in each of the four tests"],
           ["GO criterion 3", "no harm: mean change >= -0.5 points on synthetic non-geometric anomalies"],
           ["NO-GO", "pivot to P3 + P4 as the main contribution; P2 reported as exploratory"]]
    t4 = write_table(gng, ["Element", "Pre-declared rule"], tabs / "tab_p1_go_no_go", "Go/No-Go rule (frozen plan v1).",
                     "tab:go_no_go", align="ll")
    md = ["# 1. Phase summary", "",
          "**Objective.** Establish a verified view of the 2024–2026 state of the art, derive research gaps, choose the "
          "paper's direction and freeze the research plan.", "",
          "**Deliverables.** `01_related_work_report.docx` (taxonomy, reported SOTA, 36-work matrix), "
          "`02_q2_research_proposals.docx` and its Vietnamese companion, `03_research_plan_and_preregistration.docx` "
          "(frozen), `research/paper/references.bib`, and the curated evidence in `research/literature/`.", "",
          "# 2. Key results", "",
          f"![Evidence funnel of the literature pipeline, from raw API records to cited, verified works and mined full texts.]({rel(f1['png'])})", "",
          "**Table 1. Harvest coverage by source** (`outputs/tables/phase1/tab_p1_harvest_sources.tex`).", "",
          md_table(t1_rows, t1_cols), "",
          f"![Raw records by source and relevant works by publication year.]({rel(f2['png'])})", "",
          f"![Reported 1-shot image AUROC on MVTec AD and VisA, transcribed from full texts. Protocols differ (reference selection, seeds, backbones), so the plot shows the landscape, not a ranking.]({rel(f3['png'])})", "",
          "**Table 2. Reported 1-shot image AUROC** (`tab_p1_reported_sota_1shot.tex`).", "",
          md_table([[r[0], r[1], r[2], f"[@{r[3]}]"] for r in t2_rows], ["Method", "MVTec AD", "VisA", "Source"]), "",
          "Full reported tables for K ∈ {1, 2, 4, 8} (image AUROC / AUPRO) are reproduced below from the related-work report.", "",
          sota_tables_md(), "",
          "**Table 3. Pre-registered hypotheses** (`tab_p1_hypotheses.tex`).", "", md_table(hyp, ["Hypothesis", "Endpoint", "Role"]), "",
          "**Table 4. Go/No-Go rule** (`tab_p1_go_no_go.tex`).", "", md_table(gng, ["Element", "Pre-declared rule"]), "",
          "# 3. Artifacts reusable in the paper", ""]
    for a in (f1, f2, f3):
        md.append(f"- Figure: `{rel(a['pdf'])}` (vector) and `{rel(a['png'])}` (300 DPI)")
    for a in (t1, t2, t3, t4):
        md.append(f"- Table: `{rel(a['tex'])}` (booktabs) and `{rel(a['csv'])}`")
    files = [rel(x) for a in (f1, f2, f3) for x in a.values()] + [rel(x) for a in (t1, t2, t3, t4) for x in a.values()]
    return "\n".join(md), files


# ======================================================================================= Phase 2
P2_METHODS = [("patchcore_wrn50", "PatchCore (WRN-50)"), ("winclip_plus", "WinCLIP+ (ViT-B/16+)"),
              ("anomalydino_vits14_no_aug", "AnomalyDINO-S, no aug."), ("anomalydino_vits14_agnostic", "AnomalyDINO-S, agnostic"),
              ("anomalydino_vitb14_no_aug", "AnomalyDINO-B, no aug."), ("anomalydino_vitb14_agnostic", "AnomalyDINO-B, agnostic"),
              ("subspacead_vitb14", "SubspaceAD-B"), ("duoad_vitb14", "DuoAD-B")]
# MPDD (task 2.8) has no pre-registered subset; all six metal-part categories are pose-varied by design.
GEOMETRY = {"mvtec_ad": ["screw", "metal_nut", "transistor", "cable"], "visa": ["pcb1", "pcb2", "pcb3", "pcb4"],
            "mpdd": ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]}
DS_NAME = {"mvtec_ad": "MVTec AD", "visa": "VisA", "mpdd": "MPDD"}
# Sensitivity rows (accepted proposals P2-5 / P2-6) and the core variant each one is compared with.
P2_SENSITIVITY = [("patchcore_wrn50_native", "PatchCore, native protocol", "patchcore_wrn50"),
                  ("subspacead_vitl14", "SubspaceAD-L", "subspacead_vitb14"),
                  ("anomalydino_vitl14_agnostic", "AnomalyDINO-L, agnostic", "anomalydino_vitb14_agnostic")]
P2_DATASETS = ("mvtec_ad", "visa", "mpdd")


def phase2(log, resume: bool) -> tuple[str, list[str]]:
    figs, tabs = phase_figures(2), phase_tables(2)
    bs = read_json(RESULTS / "baselines" / "summary.json")
    gates = read_json(RESULTS / "reproducibility_gates.json")
    avail = read_json(RESULTS / "baseline_availability.json")
    syn = read_json(RESULTS / "synthetic_proxy_summary.json")
    fc = read_json(RESULTS / "feature_cache_summary.json")
    S = bs["summary"]
    dsets = [d for d in P2_DATASETS if any(d in S[m] for m in S)]
    shots = [1, 2, 4, 8]
    apply_style()
    colors = plt.get_cmap("tab10").colors
    pct = lambda x: 100.0 * x  # noqa: E731

    # ---- Figures 2-3: metric vs K per dataset
    out_figs = []
    for metric, label, stem in (("image_auroc", "I-AUROC (%)", "baselines_image_auroc_vs_k"),
                                ("aupro", "AUPRO@0.3 (%)", "baselines_aupro_vs_k")):
        fig, axes = plt.subplots(1, len(dsets), figsize=(3.6 * len(dsets), 2.9), sharey=False)
        for ax, ds in zip(axes, dsets):
            for i, (m, name) in enumerate(P2_METHODS):
                if m not in S or ds not in S[m]:
                    continue
                mu = np.array([pct(S[m][ds][f"k{k}"]["mean"][metric]) for k in shots])
                sd = np.array([pct(S[m][ds][f"k{k}"]["std"][metric]) for k in shots])
                ax.plot(shots, mu, marker="o", ms=3, lw=1.2, color=colors[i], label=name)
                ax.fill_between(shots, mu - sd, mu + sd, color=colors[i], alpha=0.15, lw=0)
            ax.set_xscale("log", base=2)
            ax.set_xticks(shots, [str(k) for k in shots])
            ax.set_xlabel("K (support images)")
            ax.set_title(DS_NAME[ds])
        axes[0].set_ylabel(label)
        axes[-1].legend(fontsize=6, loc="lower right")
        fig.tight_layout()
        out_figs.append(save_figure(fig, figs / stem))
    f_iauroc, f_aupro = out_figs

    # ---- Figure 4: geometry subset I-AUROC
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.6 * len(dsets), 2.9))
    geo = {}
    for ax, ds in zip(axes, dsets):
        for i, (m, name) in enumerate(P2_METHODS):
            if m not in S or ds not in S[m]:
                continue
            vals = []
            for k in shots:
                pc = S[m][ds][f"k{k}"]["per_category_mean"]
                vals.append(pct(np.mean([pc[c]["image_auroc"] for c in GEOMETRY[ds]])))
            geo[(m, ds)] = vals
            ax.plot(shots, vals, marker="o", ms=3, lw=1.2, color=colors[i], label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(shots, [str(k) for k in shots])
        ax.set_xlabel("K (support images)")
        ax.set_title(f"{DS_NAME[ds]}: geometry subset G" if ds != "mpdd" else "MPDD: all categories")
    axes[0].set_ylabel("I-AUROC (%)")
    axes[-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    f_geo = save_figure(fig, figs / "baselines_geometry_subset")

    # ---- Figure 5: published-protocol gate per category
    pp = gates["published_protocol"]
    cats = list(pp["per_category"])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    mu = [pct(np.mean([r["image_auroc"] for r in pp["per_category"][c]])) for c in cats]
    lo = [pct(min(r["image_auroc"] for r in pp["per_category"][c])) for c in cats]
    hi = [pct(max(r["image_auroc"] for r in pp["per_category"][c])) for c in cats]
    x = np.arange(len(cats))
    ax.bar(x, mu, color=CAT[0], width=0.65)
    ax.errorbar(x, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], fmt="none", ecolor="black", lw=0.8, capsize=2)
    ax.axhline(pp["reference"]["image_auroc_pct"], color=CAT[1], ls="--", lw=1, label=f"reported mean {pp['reference']['image_auroc_pct']}")
    ax.axhline(pp["measured"]["image_auroc"]["mean"], color=CAT[2], ls=":", lw=1,
               label=f"re-implementation mean {pp['measured']['image_auroc']['mean']:.2f}")
    ax.set_xticks(x, cats, rotation=45, ha="right")
    ax.set_ylim(75, 101)
    ax.set_ylabel("I-AUROC (%)")
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    f_gate = save_figure(fig, figs / "gate_anomalydino_published_protocol")

    f_syn = {"pdf": str(figs / "synthetic_proxy_examples.pdf"), "png": str(figs / "synthetic_proxy_examples.png")}
    f_area = {"pdf": str(figs / "synthetic_proxy_area_distribution.pdf"), "png": str(figs / "synthetic_proxy_area_distribution.png")}

    # ---- Table 1: main baseline table
    rows = []
    for ds in dsets:
        for m, name in P2_METHODS:
            if m not in S or ds not in S[m]:
                continue
            r = [DS_NAME[ds], name]
            for k in shots:
                e = S[m][ds][f"k{k}"]
                r.append(f"{pct(e['mean']['image_auroc']):.1f}±{pct(e['std']['image_auroc']):.1f} / "
                         f"{pct(e['mean']['pixel_auroc']):.1f} / {pct(e['mean']['aupro']):.1f}")
            rows.append(r)
    cols = ["Dataset", "Method"] + [f"K = {k}" for k in shots]
    t1 = write_table(rows, cols, tabs / "tab_p2_baselines",
                     "Baselines on the shared fixed splits: I-AUROC (mean ± std over 5 seeds) / P-AUROC / AUPRO@0.3, in %.",
                     "tab:p2_baselines", align="llllll")

    # ---- Table 2: geometry subset
    g_rows = [[DS_NAME[ds], name] + [f"{v:.1f}" for v in geo[(m, ds)]]
              for ds in dsets for m, name in P2_METHODS if (m, ds) in geo]
    t2 = write_table(g_rows, ["Dataset", "Method"] + [f"K = {k}" for k in shots], tabs / "tab_p2_geometry_subset",
                     "I-AUROC (%) on the geometry subset G (mean over its 4 categories and 5 seeds; MPDD: all 6 categories).", "tab:p2_geometry",
                     align="llrrrr")

    # ---- Table 3: gates
    det = gates["determinism"]
    gate_rows = [["Published protocol (AnomalyDINO-S, 448 px, MVTec AD, K = 1, 3 runs)",
                  f"{pp['reference']['image_auroc_pct']:.1f} ± 1.0",
                  f"{pp['measured']['image_auroc']['mean']:.2f} ± {pp['measured']['image_auroc']['std']:.2f}",
                  "PASS" if pp["passed"] else "FAIL"],
                 [f"Determinism ({len(det['units'])} units re-run in a fresh process)", "max |diff| ≤ 1e-6",
                  f"{max(u['max_abs_diff'] for u in det['units']):.1e}", "PASS" if det["passed"] else "FAIL"]]
    t3 = write_table(gate_rows, ["Gate", "Criterion", "Measured", "Verdict"], tabs / "tab_p2_gates",
                     "Reproducibility gates of Phase 2.", "tab:p2_gates", align="llll")

    # ---- Table 4: availability + efficiency
    a_rows = []
    for meth, rec in avail["methods"].items():
        a_rows.append([meth, rec.get("official_code") or "none", rec.get("commit", "")[:8] if rec.get("commit") else "-", rec["status"]])
    t4 = write_table(a_rows, ["Method", "Official code", "Commit", "Status in Phase 2"], tabs / "tab_p2_availability",
                     "Baseline code provenance (downloaded code is read, never executed).", "tab:p2_availability", align="llll")
    e_rows = []
    e_cols = ["Method"] + [f"{DS_NAME[d]} ms/img" for d in dsets] + ["Peak VRAM GB"]
    for m, name in P2_METHODS:
        if m in S and all(d in S[m] for d in dsets):
            es = [S[m][d]["k8"] for d in dsets]
            e_rows.append([name] + [f"{e['latency_ms_mean']:.0f}" for e in es] + [f"{max(e['peak_vram_gb_max'] for e in es):.2f}"])
    t5 = write_table(e_rows, e_cols, tabs / "tab_p2_efficiency",
                     "Approximate per-image latency (test features + scoring, K = 8, batch 1, fp16 where applicable) and peak "
                     "allocated VRAM of fit + scoring on the RTX 4060 Laptop GPU. Indicative only; the H4 profiler protocol "
                     "is applied in Phase 4.", "tab:p2_efficiency", align="l" + "r" * (len(e_cols) - 1))
    s_rows = [[k, str(v["n"]), f"{100 * v['accepted_fraction']:.1f}", f"{100 * v['area_frac_p05']:.3f}",
               f"{100 * v['area_frac_median']:.3f}", f"{100 * v['area_frac_p95']:.3f}"] for k, v in syn["per_type"].items()]
    t6 = write_table(s_rows, ["Type", "n", "Accepted %", "Area p5 %", "Area median %", "Area p95 %"],
                     tabs / "tab_p2_synthetic_proxy", "Synthetic development proxy (val_normal only), generator v"
                     f"{syn['generator_version']}.", "tab:p2_synthetic", align="lrrrrr")

    mp = read_json(RESULTS / "mpdd_audit.json") or {}
    mp_rows = [[c, str(a["train_normal"]), str(a["test_normal"]), str(a["test_anomalous"]),
                str(len(a["defect_types"])), f"{a['masks_checked']}/{a['test_anomalous']}", ", ".join(list(a["image_sizes"])[:2]),
                str(len(a["issues"]))] for c, a in mp.get("per_category", {}).items()]
    mp_cols = ["Category", "Train normal", "Test normal", "Test anomalous", "Defect types", "Masks OK", "Image size(s)", "Issues"]
    t7 = write_table(mp_rows, mp_cols, tabs / "tab_p2_mpdd_audit",
                     "MPDD (third, pose-varied benchmark; CC BY-NC-SA 4.0): observed composition and integrity audit.",
                     "tab:p2_mpdd", align="lrrrrrlr")
    # ---- Table 8: sensitivity rows (I-AUROC / AUPRO at K = 1 and K = 8, delta vs core variant)
    names = dict(P2_METHODS)
    sens_rows = []
    for m, name, core in P2_SENSITIVITY:
        for ds in dsets:
            if m not in S or ds not in S[m] or core not in S or ds not in S[core]:
                continue
            r = [DS_NAME[ds], name, names[core]]
            for k in (1, 8):
                a, b = S[m][ds][f"k{k}"]["mean"], S[core][ds][f"k{k}"]["mean"]
                r.append(f"{pct(a['image_auroc']):.1f} ({pct(a['image_auroc'] - b['image_auroc']):+.1f}) / "
                         f"{pct(a['aupro']):.1f} ({pct(a['aupro'] - b['aupro']):+.1f})")
            sens_rows.append(r)
    sens_cols = ["Dataset", "Sensitivity row", "Core variant", "K = 1", "K = 8"]
    t8 = write_table(sens_rows, sens_cols, tabs / "tab_p2_sensitivity",
                     "Sensitivity rows: I-AUROC / AUPRO@0.3 in % (difference to the core variant in parentheses), mean over "
                     "5 seeds. PatchCore native protocol: 256 resize, 224 center crop, 10% coreset; SubspaceAD and "
                     "AnomalyDINO with ViT-L/14.", "tab:p2_sensitivity", align="lllll")

    # ---- Table 9: paired statistics vs the reference baseline (exploratory)
    st = read_json(RESULTS / "baselines" / "statistics.json") or {"families": {}}
    ref_name = names.get(st.get("reference", ""), st.get("reference", ""))
    stat_rows = []
    for ds in dsets:
        for k in (1, 8):
            fam = st["families"].get(f"{ds}|k{k}|image_auroc")
            if not fam:
                continue
            for m, t in sorted(fam["tests"].items(), key=lambda kv: -kv[1]["median_diff_pts"]):
                if t.get("sensitivity_row"):
                    continue
                lo, hi = t["ci95_median_diff_pts"]
                stat_rows.append([DS_NAME[ds], str(k), names.get(m, m), f"{t['median_diff_pts']:+.2f}",
                                  f"[{lo:+.2f}, {hi:+.2f}]", f"{t['p_holm']:.1e}", f"{t['rank_biserial']:+.2f}",
                                  "yes" if t["reject_h0"] else "no"])
    stat_cols = ["Dataset", "K", "Compared method", "Median diff (pts)", "95% CI", "Holm p", "r_rb", "Significant"]
    t9 = write_table(stat_rows, stat_cols, tabs / "tab_p2_statistics",
                     f"Exploratory paired comparison of {ref_name} (reference) with each baseline: I-AUROC differences "
                     "over (category, seed) pairs (positive = reference better); two-sided Wilcoxon (pratt), Holm within "
                     "each (dataset, K) family, bootstrap 95% CI of the median difference.", "tab:p2_statistics",
                     align="lrlrrrrl")

    # ---- Table 10 + Figure 6: clean latency under exclusive GPU use (proposal P2-8)
    lat = read_json(RESULTS / "latency_clean.json") or {"units": {}}
    lat_rows, lat_pts = [], []
    for m, name in P2_METHODS + [(a, b) for a, b, _ in P2_SENSITIVITY]:
        us = [u for u in lat["units"].values() if u["method"] == m and u["k"] == 8]
        if not us:
            continue
        p50 = float(np.median([u["latency_ms"]["p50"] for u in us]))
        p95 = float(np.median([u["latency_ms"]["p95"] for u in us]))
        vram = max((u["peak_vram_allocated_mb"] or 0) for u in us) / 1024
        fit = float(np.median([u["fit_seconds"] for u in us]))
        excl = all(u["gpu_exclusive"] for u in us)
        lat_rows.append([name, f"{p50:.1f}", f"{p95:.1f}", f"{vram:.2f}", f"{fit:.1f}", "yes" if excl else "no"])
        if m in S and "mvtec_ad" in S[m]:
            lat_pts.append((name, p50, pct(S[m]["mvtec_ad"]["k8"]["mean"]["image_auroc"]),
                            pct(S[m]["visa"]["k8"]["mean"]["image_auroc"]) if "visa" in S[m] else None))
    lat_cols = ["Method", "p50 ms/img", "p95 ms/img", "Peak VRAM GB (scoring)", "Fit s (K = 8)", "Exclusive GPU"]
    t10 = write_table(lat_rows, lat_cols, tabs / "tab_p2_latency_clean",
                      "Clean end-to-end latency per image (test features + scoring, batch 1, K = 8, seed 42) on the RTX 4060 "
                      "Laptop GPU under exclusive use; median over 4 (dataset, category) units, val_normal query images, "
                      "CUDA-event timing after warm-up.", "tab:p2_latency", align="lrrrrl")
    f_pareto = None
    if lat_pts:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
        for ax, j, title in ((axes[0], 2, "MVTec AD, K = 8"), (axes[1], 3, "VisA, K = 8")):
            for i, pt in enumerate(lat_pts):
                if pt[j] is None:
                    continue
                ax.scatter(pt[1], pt[j], s=26, color=colors[i % 10], zorder=3, edgecolors="white", linewidths=0.8)
                ax.annotate(pt[0], (pt[1], pt[j]), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
            ax.set_xscale("log")
            ax.set_xlabel("p50 latency (ms/image, log)")
            ax.set_title(title, loc="left")
        axes[0].set_ylabel("I-AUROC (%)")
        fig.tight_layout()
        f_pareto = save_figure(fig, figs / "baselines_accuracy_vs_latency")

    novelty = (phase_src(2) / "P2_novelty_check.md").read_text(encoding="utf-8")
    novelty = re.sub(r"^#\s", "### ", novelty, flags=re.M)
    md = ["# 1. Phase summary", "",
          "**Objective.** Provide the shared measurement and data machinery and reproduce all baselines on the shared "
          "splits before any work on the proposed method.", "",
          "**Deliverables.** Metric suite (`src/fsiad/metrics/`), DINOv2 feature cache (`outputs/features/`, "
          f"{fc['n_entries']} entries, {fc['disk_gb']} GB, support and val_normal only), backbone provenance, frozen "
          f"synthetic generator (`src/fsiad/synthetic/`, {syn['n_anomalies']} anomalies in {syn['n_recipes']} recipes), "
          f"baselines (`src/fsiad/baselines/`, {bs['n_units_expected'] - bs['n_units_missing']} of {bs['n_units_expected']} "
          "category-level runs), reproducibility gates and the novelty check of proposal P1-6.", "",
          "# 2. Key results", "",
          "**Table 1. Baselines on the shared fixed splits** (`outputs/tables/phase2/tab_p2_baselines.tex`). Each cell: "
          "I-AUROC mean ± std over 5 seeds / P-AUROC / AUPRO@0.3 (%).", "", md_table(rows, cols), "",
          f"![Image AUROC versus K for all baselines (mean over 5 seeds, band = ± 1 std).]({rel(f_iauroc['png'])})", "",
          f"![AUPRO@0.3 versus K for all baselines.]({rel(f_aupro['png'])})", "",
          "**Table 2. Geometry subset G** (`tab_p2_geometry_subset.tex`), the H1 primary endpoint population.", "",
          md_table(g_rows, ["Dataset", "Method"] + [f"K = {k}" for k in shots]), "",
          f"![Image AUROC on the geometry subset G.]({rel(f_geo['png'])})", "",
          "**Table 3. Reproducibility gates** (`tab_p2_gates.tex`).", "", md_table(gate_rows, ["Gate", "Criterion", "Measured", "Verdict"]), "",
          f"![Published-protocol gate: re-implemented AnomalyDINO-S per category (bars: mean of 3 runs, whiskers: range) against the reported mean.]({rel(f_gate['png'])})", "",
          "**Table 4. Baseline provenance** (`tab_p2_availability.tex`).", "", md_table(a_rows, ["Method", "Official code", "Commit", "Status in Phase 2"]), "",
          "**Table 5. Indicative efficiency from the concurrent runs** (`tab_p2_efficiency.tex`); superseded by "
          "Table 10.", "", md_table(e_rows, e_cols), "",
          "**Table 6. Synthetic development proxy** (`tab_p2_synthetic_proxy.tex`).", "",
          md_table(s_rows, ["Type", "n", "Accepted %", "Area p5 %", "Area median %", "Area p95 %"]), "",
          f"![Synthetic anomaly types on val_normal images (red: ground truth).]({rel(f_syn['png'])})", "",
          f"![Ground-truth area distribution of the synthetic anomalies.]({rel(f_area['png'])})", "",
          "**Table 7. MPDD audit** (`tab_p2_mpdd_audit.tex`), task 2.8 / accepted proposal P0-1.", "",
          md_table(mp_rows, mp_cols), "",
          "**Table 8. Sensitivity rows** (`tab_p2_sensitivity.tex`), accepted proposals P2-5 and P2-6.", "",
          md_table(sens_rows, sens_cols) if sens_rows else "*Not run.*", "",
          "**Table 9. Exploratory paired statistics** (`tab_p2_statistics.tex`).", "",
          md_table(stat_rows, stat_cols) if stat_rows else "*Not computed.*", "",
          "**Table 10. Clean latency under exclusive GPU use** (`tab_p2_latency_clean.tex`), proposal P2-8.", "",
          md_table(lat_rows, lat_cols) if lat_rows else "*Not measured.*", "",
          (f"![Accuracy versus clean latency of the baselines (K = 8).]({rel(f_pareto['png'])})" if f_pareto else ""), "",
          "## Novelty check (accepted proposal P1-6)", "", novelty, "",
          "# 3. Artifacts reusable in the paper", ""]
    all_figs = (f_iauroc, f_aupro, f_geo, f_gate, f_syn, f_area) + ((f_pareto,) if f_pareto else ())
    all_tabs = (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10)
    for a in all_figs:
        md.append(f"- Figure: `{rel(a['pdf'])}` (vector) and `{rel(a['png'])}` (300 DPI)")
    for a in all_tabs:
        md.append(f"- Table: `{rel(a['tex'])}` (booktabs) and `{rel(a['csv'])}`")
    files = [rel(x) for a in all_figs for x in a.values()] + [rel(x) for a in all_tabs for x in a.values()]
    return "\n".join(md), files


# ======================================================================================= Phase 3
P3_VARIANTS = (("a", "(a) agnostic"), ("b", "(b) P1 only"), ("c0.5", "(c) P2, γ=0.5"), ("c0.75", "(c) P2, γ=0.75"),
               ("c1.0", "(c) P2, γ=1"), ("e", "(e) P2+P1 selected"))


def phase3(log, resume: bool) -> tuple[str, list[str]]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from select_hparams import AXES, GRID, screened_objective  # noqa: E402

    figs, tabs = phase_figures(3), phase_tables(3)
    gng = read_json(RESULTS / "go_no_go.json")
    cells = read_json(RESULTS / "go_no_go_cells.json")
    diag = read_json(RESULTS / "p3_diagnostics.json")
    sel = read_json(RESULTS / "hparam_selection" / "selection.json")
    apply_style()
    TAB = plt.get_cmap("tab10").colors
    pct = lambda x: 100.0 * x  # noqa: E731
    dsets = ("mvtec_ad", "visa")
    fams = [f"{d}_k{k}" for d in dsets for k in (1, 2)]
    fam_name = lambda f: f"{DS_NAME[f.rsplit('_k', 1)[0]]}, K = {f.rsplit('_k', 1)[1]}"  # noqa: E731

    # ---- Figure 1: screened objective marginals (max over the other axes) per hyper-parameter
    obj = {d: screened_objective(d) for d in dsets}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
    for ax, a in zip(axes.ravel(), AXES):
        i = AXES.index(a)
        for j, d in enumerate(dsets):
            o = np.moveaxis(np.nan_to_num(obj[d], nan=-1), i, 0).reshape(len(GRID[a]), -1).max(1)
            ax.plot(range(len(GRID[a])), pct(o), marker="o", ms=3, lw=1.1, color=TAB[j], label=f"{DS_NAME[d]} proxy")
        ax.set_xticks(range(len(GRID[a])), [str(v) for v in GRID[a]], fontsize=6)
        ax.set_title(a, fontsize=8)
    axes[0, 0].set_ylabel("Screened objective (%)")
    axes[1, 0].set_ylabel("Screened objective (%)")
    axes[0, -1].legend(fontsize=6)
    fig.tight_layout()
    f_marg = save_figure(fig, figs / "selection_marginals")

    # ---- Figure 2: Go/No-Go paired differences per category (geometric: c - a; non-geometric: e - a)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.8), sharey=True)
    for ax, f in zip(axes, fams):
        ds, K = f.rsplit("_k", 1)
        cats = GEOMETRY[ds]
        for j, (part, v, lab) in enumerate((("geo", "c", "geometric: (c) − (a)"), ("nongeo", "e", "non-geometric: (e) − (a)"))):
            for ci, c in enumerate(cats):
                ys = [pct(cells[f"{ds}|{c}|{s}"][K][part][v] - cells[f"{ds}|{c}|{s}"][K][part]["a"])
                      for s in (42, 123, 456, 789, 2026)]
                ax.scatter(np.full(len(ys), ci + (j - 0.5) * 0.3), ys, s=8, color=TAB[j], label=lab if ci == 0 else None)
        ax.axhline(0, color="black", lw=0.6)
        ax.axhline(1, color="gray", ls=":", lw=0.7)
        ax.axhline(-0.5, color="gray", ls="--", lw=0.7)
        ax.set_xticks(range(len(cats)), cats, rotation=45, ha="right", fontsize=6)
        ax.set_title(fam_name(f), fontsize=7)
    axes[0].set_ylabel("Paired I-AUROC difference (pts)")
    axes[0].legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    f_gng = save_figure(fig, figs / "go_no_go_paired_differences")

    # ---- Figure 3: component ablation (exploratory)
    S = diag["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    x = np.arange(len(fams))
    wbar = 0.13
    for ax, part, title in ((axes[0], "geo", "Geometric anomalies"), (axes[1], "nongeo", "Non-geometric anomalies")):
        for j, (v, lab) in enumerate(P3_VARIANTS):
            ax.bar(x + (j - 2.5) * wbar, [pct(S[f][part][v]) for f in fams], wbar, color=TAB[j], label=lab)
        ax.set_xticks(x, [fam_name(f) for f in fams], rotation=20, ha="right", fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(50, 100)
    axes[0].set_ylabel("I-AUROC (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=6, loc="lower center", ncol=len(P3_VARIANTS), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    f_abl = save_figure(fig, figs / "component_ablation")

    # ---- Figure 4: mechanism on normal images (agnostic NN outside the alignment window) by alignment confidence
    bins = list(S[fams[0]]["mechanism_normals"])
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for j, f in enumerate(fams):
        ys = [pct(S[f]["mechanism_normals"][b].get("frac_agn_nn_beyond_w_patch_weighted_mean", np.nan)) for b in bins]
        ax.plot(range(len(bins)), ys, marker="o", ms=3, lw=1.1, color=TAB[j], label=fam_name(f))
    ax.set_xticks(range(len(bins)), [f"ρ {b}" for b in bins])
    ax.set_ylabel("Normal patches with agnostic\nNN outside window w (%)", fontsize=7)
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    f_mech = save_figure(fig, figs / "mechanism_normals_by_confidence")

    # ---- Tables
    c_rows = [[DS_NAME[d], DS_NAME["visa" if d == "mvtec_ad" else "mvtec_ad"]] +
              [str(gng["selected_configs"][d][a]) for a in AXES] + [sel["hashes"][d]["sha256"][:12]] for d in dsets]
    c_cols = ["Target", "Selected on proxy of"] + AXES + ["SHA-256 (prefix)"]
    t1 = write_table(c_rows, c_cols, tabs / "tab_p3_selected_configs",
                     "Hyper-parameters selected on the cross-dataset synthetic proxy (v2.0) and hashed before any test "
                     "evaluation.", "tab:p3_selected", align="ll" + "r" * len(AXES) + "l")
    fam = gng["family_c_vs_a_geometric"]["tests"]
    g_rows = []
    for f in fams:
        t, cr, dm = fam[f], gng["criteria"][f], gng["descriptive_means"][f]
        g_rows.append([fam_name(f), f"{pct(dm['geo_a']):.1f}", f"{pct(dm['geo_c']):.1f}", f"{pct(t['median_diff']):+.2f}",
                       f"{t['p_holm']:.2f}", f"{pct(cr['no_harm_nongeo_mean_change_e_minus_a']):+.1f}",
                       "pass" if (cr["holm_p_below_0.05_and_positive"] and cr["median_improvement_at_least_1pt"]
                                  and cr["no_harm_ok"]) else "fail"])
    g_cols = ["Family", "Geo (a) %", "Geo (c) %", "Median (c)−(a) pts", "Holm p", "Non-geo (e)−(a) pts", "Criteria"]
    t2 = write_table(g_rows, g_cols, tabs / "tab_p3_go_no_go",
                     f"Go/No-Go pilot (plan Section 5) on the synthetic-geometric proxy, 20 (category, seed) pairs per "
                     f"family. Decision: {gng['decision']}.", "tab:p3_gonogo", align="lrrrrrl")
    a_rows = [[fam_name(f), part] + [f"{pct(S[f][pk][v]):.1f}" for v, _ in P3_VARIANTS]
              for f in fams for part, pk in (("geometric", "geo"), ("non-geometric", "nongeo"))]
    a_cols = ["Family", "Anomalies"] + [lab for _, lab in P3_VARIANTS]
    t3 = write_table(a_rows, a_cols, tabs / "tab_p3_component_ablation",
                     "Exploratory component ablation (post NO-GO): mean I-AUROC (%) over 20 (category, seed) pairs.",
                     "tab:p3_ablation", align="ll" + "r" * len(P3_VARIANTS))
    m_rows = []
    for f in fams:
        for b in bins:
            m = S[f]["mechanism_normals"][b]
            if not m.get("n_images"):
                m_rows.append([fam_name(f), b, "0", "-", "-", "-", "-"])
                continue
            m_rows.append([fam_name(f), b, str(m["n_images"]), f"{pct(m['frac_agn_nn_beyond_w_patch_weighted_mean']):.1f}",
                           f"{m['median_disp_tokens_patch_weighted_mean']:.2f}", f"{m['median_dpos_over_dagn_patch_weighted_mean']:.2f}",
                           f"{pct(m['frac_dpos_over_dagn_gt_2_patch_weighted_mean']):.1f}"])
    m_cols = ["Family", "Alignment ρ", "Normal images", "Agn. NN outside w %", "Median displacement (tokens)",
              "Median d_pos/d_agn", "d_pos > 2 d_agn %"]
    t4 = write_table(m_rows, m_cols, tabs / "tab_p3_mechanism",
                     "Exploratory mechanism analysis on normal proxy images: where the position-agnostic nearest neighbour "
                     "lies relative to the position predicted by the best alignment hypothesis.", "tab:p3_mechanism",
                     align="llrrrrr")
    t_files = [t1, t2, t3, t4]

    # ---- Figure 5 / Table 5: oracle-alignment experiment (accepted P3-3, exploratory), if it has been run
    ora = read_json(RESULTS / "p3_oracle_alignment.json") if (RESULTS / "p3_oracle_alignment.json").exists() else None
    f_ora, ora_md = None, []
    if ora:
        O = ora["summary"]
        modes = (("est", "estimated (pipeline)"), ("bestfit", "best-fit (oracle-favourable)"),
                 ("kp_est", "known pose: estimated"), ("kp_oracle", "known pose: exact"))
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
        wb = 0.2
        for ax, part, title in ((axes[0], "geo", "Geometric anomalies"), (axes[1], "nongeo", "Non-geometric anomalies")):
            for j, (mkey, lab) in enumerate(modes):
                ax.bar(x + (j - 1.5) * wb, [O[f][mkey][part + "_delta_c1.0_minus_a_points"] for f in fams], wb,
                       color=TAB[j], label=lab)
            ax.axhline(0, color="black", lw=0.6)
            ax.set_xticks(x, [fam_name(f) for f in fams], rotation=20, ha="right", fontsize=6)
            ax.set_title(title, fontsize=8)
        axes[0].set_ylabel("I-AUROC change, γ = 1 vs (a) (pts)", fontsize=7)
        h_, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h_, l_, fontsize=6, loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        f_ora = save_figure(fig, figs / "oracle_alignment")
        o_rows = []
        for f in fams:
            for mkey, lab in modes:
                r = O[f][mkey]
                mech = r.get("mechanism_normals", {})
                o_rows.append([fam_name(f), lab, f"{pct(r['geo']['a']):.1f}", f"{pct(r['geo']['c1.0']):.1f}",
                               f"{r['geo_delta_c1.0_minus_a_points']:+.1f}", f"{r['nongeo_delta_c1.0_minus_a_points']:+.1f}",
                               f"{pct(mech['frac_agn_nn_beyond_w']):.1f}" if mech else "-", f"{pct(r['used_frac']):.0f}"])
        o_cols = ["Family", "Alignment", "Geo (a) %", "Geo (c, γ=1) %", "Geo Δ pts", "Non-geo Δ pts",
                  "Agn. NN outside w %", "Tokens with position term %"]
        t5 = write_table(o_rows, o_cols, tabs / "tab_p3_oracle_alignment",
                         "Exploratory oracle-alignment experiment (accepted proposal P3-3): effect of the uncalibrated "
                         "position-aware score at full weight (γ = 1) under estimated, best-fit and exactly known alignment. "
                         "Mean over 20 (category, seed) pairs; known-pose rows use rigidly warped proxy images.",
                         "tab:p3_oracle", align="llrrrrrr")
        t_files.append(t5)
        errs = ", ".join(f"{fam_name(f)}: {O[f]['kp_est_vs_oracle_median_token_error']:.1f}" for f in fams)
        ora_md = ["**Table 5. Exploratory oracle-alignment experiment** (`tab_p3_oracle_alignment.tex`; accepted P3-3, "
                  "not confirmatory).", "", md_table(o_rows, o_cols), "",
                  f"Median token error of the pipeline estimate against the exact alignment on warped normal images: {errs}.", "",
                  f"![Change in I-AUROC caused by the position-aware score at γ = 1, by alignment mode.]({rel(f_ora['png'])})", ""]

    md = ["# 1. Phase summary", "",
          "**Objective.** Implement the frozen method (P2 alignment + P1 region calibration, plan v4), select its "
          "hyper-parameters on the cross-dataset synthetic proxy, hash them, and take the pre-registered Go/No-Go "
          "decision on the synthetic-geometric development proxy. No test split and no MPDD data were read.", "",
          f"**Decision: {gng['decision']}.** Rule: {gng['rule']}. On NO-GO the plan pre-declares the pivot to P3 + P4.", "",
          "# 2. Key results", "",
          "**Table 1. Selected configurations** (`outputs/tables/phase3/tab_p3_selected_configs.tex`).", "",
          md_table(c_rows, c_cols), "",
          f"![Screened selection objective per hyper-parameter value (maximum over all other axes).]({rel(f_marg['png'])})", "",
          "**Table 2. Go/No-Go pilot** (`tab_p3_go_no_go.tex`).", "", md_table(g_rows, g_cols), "",
          f"![Paired differences per (category, seed): geometric (c) − (a) and non-geometric (e) − (a); dotted line "
          f"+1 pt (GO threshold), dashed line −0.5 pt (no-harm limit).]({rel(f_gng['png'])})", "",
          "**Table 3. Exploratory component ablation** (`tab_p3_component_ablation.tex`; not confirmatory).", "",
          md_table(a_rows, a_cols), "",
          f"![Exploratory component ablation.]({rel(f_abl['png'])})", "",
          "**Table 4. Exploratory mechanism analysis on normal images** (`tab_p3_mechanism.tex`).", "",
          md_table(m_rows, m_cols), "",
          f"![Share of normal patches whose position-agnostic nearest neighbour lies outside the alignment window, by "
          f"alignment confidence.]({rel(f_mech['png'])})", "",
          *ora_md,
          "# 3. Artifacts reusable in the paper", ""]
    all_figs = (f_marg, f_gng, f_abl, f_mech) + ((f_ora,) if f_ora else ())
    for a in all_figs:
        md.append(f"- Figure: `{rel(a['pdf'])}` (vector) and `{rel(a['png'])}` (300 DPI)")
    for a in t_files:
        md.append(f"- Table: `{rel(a['tex'])}` (booktabs) and `{rel(a['csv'])}`")
    files = [rel(x) for a in all_figs for x in a.values()] + [rel(x) for a in t_files for x in a.values()]
    return "\n".join(md), files


def phase4(log, resume: bool) -> tuple[str, list[str]]:
    from phase4_report import build  # noqa: E402  (scripts/reporting is on sys.path)
    return build(log)


BUILDERS = {0: phase0, 1: phase1, 2: phase2, 3: phase3, 4: phase4}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("build_phase_report")
    if args.phase not in BUILDERS:
        log.error(f"no phase-report builder for phase {args.phase} yet")
        return 1
    body, files = BUILDERS[args.phase](log, args.auto_resume)
    review = phase_src(args.phase) / f"P{args.phase}_review.md"
    outcome = None
    if review.exists():
        missing = validate_review(review)
        if missing:
            raise SystemExit(f"review {review} lacks sections {missing}")
        txt = review.read_text(encoding="utf-8")
        m = re.search(r"\*\*Outcome:\*\*\s*(AS EXPECTED|PARTIALLY AS EXPECTED|NOT AS EXPECTED)", txt)
        if not m:
            raise SystemExit(f"review {review} must state **Outcome:** one of {OUTCOMES}")
        outcome = m.group(1)
        body += "\n\n---\n\n# 4. Phase review\n\n" + re.sub(r"^#\s", "## ", txt, flags=re.M)
    else:
        body += "\n\n---\n\n# 4. Phase review\n\n*Pending: written after inspecting the results above.*"
    name = f"P{args.phase}_phase_report"
    atomic_write_text(phase_src(args.phase) / f"{name}.md", body)  # generated: edit the builder or the review
    phase = next(p for p in load_definition()["phases"] if p["id"] == args.phase)
    registry = load_registry()
    out, _ = build_one(args.phase, name, f"Phase {args.phase} Report — {phase['name']}",
                       "Results, paper-ready figures and tables, and the phase review", registry,
                       make_cite_formatter(registry), {}, log, landscape=False)
    last_task = phase["tasks"][-1]["id"]
    if outcome:
        record_task(last_task, "[DONE]", f"Phase report with {sum(f.endswith('.pdf') for f in files)} figures and "
                 f"{sum(f.endswith('.tex') for f in files)} tables; review outcome: {outcome}.",
                 [rel(out), rel(review)] + files, render=False)
        set_review(args.phase, rel(review), outcome)
    else:
        record_task(last_task, "[IN PROGRESS]", "Phase report built; review pending.", [rel(out)] + files)
    log.info(f"phase {args.phase} report: {rel(out)} ({len(files)} figure/table files); review outcome: {outcome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
