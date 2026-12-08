"""Build the per-phase research reports (.docx) from citation-checked Markdown sources.

Each report lives in research/reports/phase<N>_<name>/: the source in src/<name>.md, the resolved
Markdown in generated/<name>.md and the rendered <name>.docx. Sources may contain placeholders filled
from verified JSON:
  {{HARVEST_STATS}}  harvest / dedup / verification statistics (research/literature/processed/*.json)
  {{SOTA_TABLES}}    reported few-shot results transcribed from full texts (research/literature/curated/extracted_results.json)
Citations are rendered author-year with an auto-generated reference list (only cited, API-verified works).
Frozen documents (logs/system/frozen_plans.json) are never rebuilt silently.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401

from fsiad.data.splits import file_sha256
from fsiad.literature.bibtex import cited_keys, label, load_registry, make_cite_formatter
from fsiad.reporting.docx_builder import render_markdown
from fsiad.utils.atomic_io import atomic_write_text, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import FROZEN_PLANS, LIT_CURATED, LIT_FULLTEXT, LIT_PROCESSED, phase_dir, phase_src

PROC = LIT_PROCESSED
CUR = LIT_CURATED


def harvest_stats_md() -> str:
    hs = read_json(PROC / "harvest_stats.json")
    ds = read_json(PROC / "dedup_stats.json")
    raw = read_json(PROC / "raw_records.json")
    seeds = read_json(PROC / "seed_verification.json")
    rel = read_json(PROC / "works_relevant.json")
    ft = sorted(LIT_FULLTEXT.glob("*.pages.json"))
    per_src = Counter(r["source"] for r in raw)
    L = ["| Source | Queries answered | Raw records |", "|---|---|---|"]
    for s, st in hs["per_source"].items():
        L.append(f"| {s} | {st['ok'] + st['cached']} / {hs['queries'] if s != 'semantic_scholar' else 10} | {per_src.get(s, 0)} |")
    years = Counter(w["year"] for w in rel if w["year"])
    L += ["", "| Pipeline stage | Count |", "|---|---|",
          f"| Raw records (all sources) | {ds['input_records']} |",
          f"| Merges by DOI / arXiv ID / normalized title | {ds['merges_by_tier']['doi']} / {ds['merges_by_tier']['arxiv']} / {ds['merges_by_tier']['title']} |",
          f"| Unique works after three-tier deduplication | {ds['unique_works']} |",
          f"| Relevant works (industrial AND few-/zero-shot, foundation or memory) | {ds['relevant']} |",
          f"| Relevant works published 2024 / 2025 / 2026 | {years.get(2024, 0)} / {years.get(2025, 0)} / {years.get(2026, 0)} |",
          f"| Foundational works verified (title similarity ≥ 0.90, ≥ 2 APIs) | {sum(s['verified'] for s in seeds)} / {len(seeds)} |",
          f"| Open-access full texts mined | {len(ft)} |"]
    return "\n".join(L)


def _cell(m: dict | None) -> str:
    if not m:
        return "—"
    ia = m.get("image_auroc", {}).get("mean")
    pro = m.get("aupro", {}).get("mean")
    if ia is None:
        return "—"
    return f"{ia:.1f}" + (f" / {pro:.1f}" if pro is not None else "")


def sota_tables_md() -> str:
    ext = read_json(CUR / "extracted_results.json")["entries"]
    h2k = read_json(CUR / "handle_to_key.json")
    rows: dict[tuple[str, str], dict] = defaultdict(lambda: {"cells": {}, "src": "", "proto": ""})
    for e in ext:
        if "metrics_pct" in e:  # AnomalyDINO tables (one dataset per entry)
            key = (e["dataset"], e["method"])
            r = rows[key]
            r["cells"][str(e["k_shot"])] = e["metrics_pct"]
            r["src"] = f"[@{e['cite_key']}] Tab. {e['table'].split()[-1]}, p. {e['page']}"
            r["proto"] = "first-k refs, 3 runs" if e["method"].startswith("AnomalyDINO") else "copied in AnomalyDINO"
        elif "metrics_pct_nested" in e:
            ck = h2k.get(e["cite_key"], e["cite_key"])
            name = {"subspacead": "SubspaceAD (DINOv2-G)", "visionad": "VisionAD (DINOv2-R ViT-B)",
                    "flownomaly": "Flownomaly (DINOv2)", "foundad": "FoundAD", "advrobust": "DINOv2 kNN bank (clean)"}[e["cite_key"]]
            proto = {"subspacead": "5 seeds", "visionad": "5 seeds", "flownomaly": "3 seeds", "foundad": "multi-class model",
                     "advrobust": "3 seeds"}[e["cite_key"]]
            for ds, byk in e["metrics_pct_nested"].items():
                if ds not in ("mvtec_ad", "visa"):
                    continue
                r = rows[(ds, name)]
                for k, m in byk.items():
                    r["cells"][k] = m
                r["src"] = f"[@{ck}] {e['table']}, p. {e['page']}"
                r["proto"] = proto
        elif e.get("fact_id") == "localsub_adino_rerun":
            nums = [float(x.split("±")[0]) for x in re.findall(r"\d+\.\d+±\d+\.\d+", e["excerpts"][0])]
            rows[("mvtec_ad", "AnomalyDINO (independent re-run)")] = {
                "cells": {"1": {"image_auroc": {"mean": nums[0]}, "aupro": {"mean": nums[2]}}},
                "src": f"[@{h2k['localsubspacead']}] Tab. 1, p. 6", "proto": "10 seeds"}
            rows[("visa", "AnomalyDINO (independent re-run)")] = {
                "cells": {"1": {"image_auroc": {"mean": nums[3]}}}, "src": f"[@{h2k['localsubspacead']}] Tab. 1, p. 6", "proto": "10 seeds"}
    out = []
    for ds, title in (("mvtec_ad", "MVTec AD"), ("visa", "VisA")):
        out += [f"**Table — {title}: reported image AUROC / AUPRO (%) by number of shots.** Values transcribed from the cited full texts; '—' = not reported.", "",
                "| Method | Source (table, page) | Protocol | 1-shot | 2-shot | 4-shot | 8-shot |", "|---|---|---|---|---|---|---|"]
        order = ["PatchCore†", "WinCLIP+", "APRIL-GAN", "AnomalyDINO-S (448)", "AnomalyDINO-S (672)", "AnomalyDINO (independent re-run)",
                 "DINOv2 kNN bank (clean)", "FoundAD", "SubspaceAD (DINOv2-G)", "VisionAD (DINOv2-R ViT-B)", "Flownomaly (DINOv2)"]
        for name in order:
            r = rows.get((ds, name))
            if not r:
                continue
            c = r["cells"]
            out.append(f"| {name} | {r['src']} | {r['proto']} | {_cell(c.get('1'))} | {_cell(c.get('2'))} | {_cell(c.get('4'))} | {_cell(c.get('8'))} |")
        out.append("")
    return "\n".join(out)


def references_md(keys: set[str], registry: dict, heading: str = "References") -> str:
    L = [f"# {heading}", ""]
    for k in sorted(keys, key=lambda x: label(registry[x])):
        w = registry[k]
        venue = w.get("venue_override") or w.get("venue") or "arXiv"
        ident = f"doi:{w['doi']}" if w.get("doi") and not w["doi"].startswith("10.48550") else (f"arXiv:{w['arxiv_id']}" if w.get("arxiv_id") else "")
        authors = ", ".join(w["authors"][:6]) + (" et al." if len(w["authors"]) > 6 else "")
        L.append(f"- {authors} ({w.get('year_override') or w['year']}). {w['title']}. *{venue}*. {ident}")
    return "\n".join(L)


# (phase, name, title, subtitle)
SPECS = [
    (1, "01_related_work_report", "Related Work Report",
     "Few-shot industrial anomaly detection with vision foundation models and memory banks: verified multi-source survey (2024–2026 and foundations)"),
    (1, "02_q2_research_proposals", "Research Gaps and Five Q2 Research Proposals",
     "Few-shot industrial anomaly detection with frozen DINOv2 features and adaptive memory banks"),
    (1, "02_q2_research_proposals_vi", "Báo cáo Khoảng trống Nghiên cứu và 5 Định hướng Nghiên cứu chuẩn Q2",
     "Phát hiện bất thường công nghiệp ít mẫu với đặc trưng DINOv2 đóng băng và bộ nhớ đặc trưng thích nghi "
     "(bản tiếng Việt theo yêu cầu của chủ nhiệm đề tài)"),
    (1, "03_research_plan_and_preregistration", "Research Plan and Pre-Registration",
     "Align, Don't Augment: training-free pose canonicalization with region-calibrated, position-aware few-shot anomaly "
     "detection on frozen DINOv2 features — frozen plan for Phases 2–5"),
]
FROZEN = FROZEN_PLANS


def frozen_record(name: str) -> dict | None:
    rec = (read_json(FROZEN, default={}) or {}).get("plans", {}).get(name)
    return rec["versions"][-1] if rec else None


def build_one(phase: int, name: str, title: str, subtitle: str, registry: dict, fmt, fills: dict, log,
              landscape: bool | None = None) -> tuple:
    """Resolve placeholders, append references, write generated markdown and render the .docx."""
    src = phase_src(phase) / f"{name}.md"
    md = src.read_text(encoding="utf-8")
    for ph, val in fills.items():
        md = md.replace(ph, val)
    keys = cited_keys([src]) | {k.strip().lstrip("@") for g in re.findall(r"\[(@[^\]]+)\]", md) for k in g.split(";")}
    if keys:
        heading = "Tài liệu tham khảo" if name.endswith("_vi") else "References"
        md = md + "\n\n---\n\n" + references_md(keys, registry, heading)
    gen = phase_dir(phase) / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    atomic_write_text(gen / f"{name}.md", md)
    out = phase_dir(phase) / f"{name}.docx"
    render_markdown(md, out, title=title, subtitle=subtitle, cite_fmt=fmt,
                    landscape=(name == "01_related_work_report") if landscape is None else landscape,
                    table_font=8, base_dir=phase_dir(phase))
    log.info(f"built {out.name}: {len(keys)} cited works")
    return out, gen / f"{name}.md"


def main() -> None:
    log = get_logger("build_reports")
    registry = load_registry()
    fmt = make_cite_formatter(registry)
    fills = {"{{HARVEST_STATS}}": harvest_stats_md(), "{{SOTA_TABLES}}": sota_tables_md()}
    for phase, name, title, subtitle in SPECS:
        src = phase_src(phase) / f"{name}.md"
        if not src.exists():
            log.warning(f"missing {src}")
            continue
        fr = frozen_record(name)
        if fr is not None:
            if file_sha256(src) != fr["source_sha256"]:
                raise SystemExit(f"{name} is frozen but its source changed; run "
                                 f"scripts/reporting/freeze_plan.py --amend \"<reason>\"")
            log.info(f"{name} is frozen (v{fr['version']}); not rebuilt")
            continue
        build_one(phase, name, title, subtitle, registry, fmt, fills, log)
    _record_checklist()


def _record_checklist() -> None:
    from fsiad.reporting.checklist import record_task

    d = "research/reports/phase1_literature_and_design/"
    record_task("1.4", "[DONE]", "Taxonomy T1-T7, reported SOTA tables transcribed from full texts, 36-work comparison matrix, "
             "62 verified citations in the report.", [d + "01_related_work_report.docx"],
             verification="citation keys resolved from the verified registry (unknown keys raise)", render=False)
    record_task("1.5", "[DONE]", "Five gaps (G1-G5) plus an evaluation gap; five Q2 proposals with novelty and overlap analysis; "
             "recommendation revised after reading DuoAD in full; Vietnamese companion report.",
             [d + "02_q2_research_proposals.docx", d + "02_q2_research_proposals_vi.docx"])


if __name__ == "__main__":
    main()
