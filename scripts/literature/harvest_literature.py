"""Phase 1 / Step 2: parallel multi-source literature harvest with verification.

Stages (each resumable; HTTP responses are cached in literature/raw/):
  1. harvest   - 60 combined queries x 6 APIs (OpenAlex, Crossref, arXiv, Semantic Scholar, Europe PMC, HF Papers)
  2. seeds     - verify mandatory foundational works by title match against API responses
  3. dedup     - DOI -> arXiv ID -> normalized title; relevance/recency scoring
  4. fulltext  - download OA PDFs (arXiv) for the top-N recent few-shot works and mine table snippets

Usage:  python scripts/literature/harvest_literature.py --auto-resume [--stage all|harvest|seeds|dedup|fulltext] [--top-n 12]
"""
from __future__ import annotations

import argparse
import asyncio
import time

import _bootstrap  # noqa: F401
from dotenv import load_dotenv

from fsiad.literature.pipeline import LIT, dedup, download_pdfs, mine_pdf, run_harvest, score_work, verify_seeds
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_LITERATURE, PROJECT_ROOT

PROC = LIT / "processed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--stage", default="all", choices=["all", "harvest", "seeds", "dedup", "fulltext"])
    ap.add_argument("--top-n", type=int, default=12)
    ap.add_argument("--force-fulltext", nargs="*", default=["2405.14529"], help="arXiv IDs always mined (AnomalyDINO)")
    args = ap.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    log = get_logger("harvest_literature")
    cfg = load_config(CONFIG_LITERATURE / "literature.yaml")
    state = ResumableState(PROJECT_ROOT / "outputs/checkpoints/literature.state.json", resume=args.auto_resume)
    run = lambda s: args.stage in ("all", s)  # noqa: E731

    if run("harvest") and not state.is_done("harvest"):
        t0 = time.time()
        recs, stats = asyncio.run(run_harvest(cfg, log, use_cache=args.auto_resume))
        stats["seconds"] = round(time.time() - t0, 1)
        atomic_write_json(PROC / "raw_records.json", recs)
        atomic_write_json(PROC / "harvest_stats.json", stats)
        log.info(f"harvest: {len(recs)} raw records; stats={stats['per_source']} errors={stats['errors']}")
        state.mark_done("harvest", {"n_records": len(recs)})

    if run("seeds") and not state.is_done("seeds"):
        seeds = asyncio.run(verify_seeds(cfg, log, use_cache=args.auto_resume))
        atomic_write_json(PROC / "seed_verification.json", seeds)
        bad = [s["key"] for s in seeds if not s["verified"]]
        log.info(f"seeds: {len(seeds) - len(bad)}/{len(seeds)} verified; unverified={bad}")
        state.mark_done("seeds", {"unverified": bad})

    if run("dedup") and not state.is_done("dedup"):
        recs = read_json(PROC / "raw_records.json")
        seeds = read_json(PROC / "seed_verification.json")
        for s in seeds:  # seed records join the pool so they dedup with harvested copies
            for r in s["records"]:
                recs.append({**r, "query": "seed:" + s["key"]})
        works, dstats = dedup(recs)
        for w in works:
            w.update(score_work(w))
        seed_titles = {s["key"]: s for s in seeds if s["verified"]}
        from fsiad.literature.pipeline import title_similarity

        for w in works:
            w["seed_key"] = next((k for k, s in seed_titles.items() if title_similarity(w["title"], s["expected_title"]) >= 0.9), "")
        works.sort(key=lambda w: -w["score"])
        relevant = [w for w in works if w["relevant"] or w["seed_key"]]
        atomic_write_json(PROC / "works_dedup.json", works)
        atomic_write_json(PROC / "works_relevant.json", relevant)
        dstats["relevant"] = len(relevant)
        dstats["relevant_2024_2026"] = sum(1 for w in relevant if (w["year"] or 0) >= 2024)
        atomic_write_json(PROC / "dedup_stats.json", dstats)
        log.info(f"dedup: {dstats}")
        state.mark_done("dedup", dstats)

    if run("fulltext") and not state.is_done("fulltext"):
        relevant = read_json(PROC / "works_relevant.json")
        cand = [w for w in relevant if (w["year"] or 0) >= 2024 and w["arxiv_id"] and w["fewshot"] and w["industrial"]]
        top = [w for w in relevant if w["arxiv_id"] in args.force_fulltext]
        for w in cand:
            if len(top) >= args.top_n:
                break
            if w not in top:
                top.append(w)
        pdfs = asyncio.run(download_pdfs(top, cfg, log))
        mined = []
        for w in top:
            if w["arxiv_id"] in pdfs:
                m = mine_pdf(pdfs[w["arxiv_id"]], w["arxiv_id"])
                m["title"] = w["title"]
                mined.append(m)
        atomic_write_json(PROC / "fulltext_top.json", [{k: w[k] for k in ("title", "arxiv_id", "year", "score")} for w in top])
        atomic_write_json(PROC / "fulltext_snippets.json", mined)
        log.info(f"fulltext: {len(pdfs)}/{len(top)} PDFs, {sum(len(m['table_snippets']) for m in mined)} table snippets")
        state.mark_done("fulltext", {"n_pdfs": len(pdfs)})

    _record_checklist(args, state)


def _record_checklist(args, state) -> None:
    if args.stage == "all" and all(state.is_done(s) for s in ("harvest", "seeds", "dedup", "fulltext")):
        from fsiad.reporting.checklist import record_task

        hs, ds = read_json(PROC / "harvest_stats.json"), read_json(PROC / "dedup_stats.json")
        seeds = read_json(PROC / "seed_verification.json")
        record_task("1.1", "[DONE]", f"{hs['requests']} asynchronous requests ({hs['queries']} combined queries) to six APIs with "
                 "cached responses; Semantic Scholar limited to cache-only after HTTP 429 (documented deviation).",
                 ["research/literature/raw/", "research/literature/processed/harvest_stats.json"], render=False)
        record_task("1.2", "[DONE]", f"{sum(s['verified'] for s in seeds)}/{len(seeds)} foundational works verified; "
                 f"{ds['input_records']} records -> {ds['unique_works']} unique -> {ds['relevant']} relevant.",
                 ["research/literature/processed/"], render=False)
        n_ft = len(list((LIT / "fulltext").glob("*.pages.json")))
        record_task("1.3", "[DONE]", f"{n_ft} open-access full texts mined; numbers transcribed by regex with verbatim excerpts.",
                 ["research/literature/curated/extracted_results.json"],
                 verification="tests/literature/test_literature.py re-locates every excerpt in the full text")


if __name__ == "__main__":
    main()
