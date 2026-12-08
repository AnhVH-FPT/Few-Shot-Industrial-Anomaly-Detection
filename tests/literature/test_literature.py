"""Zero-fabrication gates for the literature pipeline."""
from __future__ import annotations

import re

import pytest

from fsiad.literature.bibtex import cited_keys, load_registry
from fsiad.utils.atomic_io import read_json
from fsiad.utils.paths import LIT_CURATED, LIT_FULLTEXT, LIT_PROCESSED, PAPER, REPORTS, phase_dir, phase_src

PROC = LIT_PROCESSED
CUR = LIT_CURATED
pytestmark = pytest.mark.skipif(not (PROC / "works_dedup.json").exists(), reason="run scripts/harvest_literature.py first")


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_mandatory_seed_papers_verified():
    seeds = read_json(PROC / "seed_verification.json")
    mandatory = {"roth2022patchcore", "defard2021padim", "cohen2020spade", "huang2022regad", "jeong2023winclip",
                 "oquab2024dinov2", "damm2025anomalydino", "li2024musc", "li2024promptad", "zhu2024inctrl",
                 "bergmann2019mvtec", "bergmann2021mvtec", "zou2022visa"}
    status = {s["key"]: s["verified"] for s in seeds}
    assert all(status.get(k) for k in mandatory), {k: status.get(k) for k in mandatory if not status.get(k)}


def test_every_registry_key_resolves_to_verified_record():
    reg = load_registry()  # raises KeyError on any unverifiable entry
    for key, w in reg.items():
        assert w["title"] and w["authors"] and w["year"], key


def test_citations_bib_consistent():
    reg = load_registry()
    sources = sorted(REPORTS.rglob("*.md")) + sorted(PAPER.rglob("*.tex"))
    cited = cited_keys(sources)
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"^@\w+\{([^,]+),", bib, re.M))
    assert cited, "no citations found"
    assert cited <= set(reg), sorted(cited - set(reg))
    assert bib_keys == cited, {"missing": sorted(cited - bib_keys), "orphans": sorted(bib_keys - cited)}


def test_extracted_numbers_have_verbatim_excerpts_in_fulltext():
    ext = read_json(CUR / "extracted_results.json", default=None)
    if ext is None:
        pytest.skip("no curated extractions yet")
    for e in ext["entries"]:
        pages = read_json(LIT_FULLTEXT / f"{e['arxiv_id']}.pages.json")
        page_txt = _ws(pages["pages"][e["page"] - 1])
        for ex in e["excerpts"]:
            assert _ws(ex) in page_txt, f"{e['arxiv_id']} p{e['page']}: excerpt not found: {ex[:80]}"


def test_unverified_label_present_in_proposals():
    p = phase_src(1) / "02_q2_research_proposals.md"
    if not p.exists():
        pytest.skip("proposals not generated yet")
    txt = p.read_text(encoding="utf-8")
    assert txt.count("[UNVERIFIED / PENDING EXECUTION]") >= 10


def test_at_least_50_verified_citations_and_vietnamese_companion():
    sources = sorted(REPORTS.rglob("*.md"))
    assert len(cited_keys(sources)) >= 50
    vi = phase_src(1) / "02_q2_research_proposals_vi.md"
    assert vi.exists() and vi.read_text(encoding="utf-8").count("[UNVERIFIED / PENDING EXECUTION]") >= 10
    assert (phase_dir(1) / "02_q2_research_proposals_vi.docx").stat().st_size > 10_000
