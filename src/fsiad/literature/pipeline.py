"""Harvest -> 3-tier dedup -> scoring -> seed verification -> OA full-text mining."""
from __future__ import annotations

import asyncio
import difflib
import itertools
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import aiohttp

from ..utils.atomic_io import atomic_write_bytes, atomic_write_json, read_json
from ..utils.paths import LITERATURE
from .sources import Harvester, arxiv_from_any

LIT = LITERATURE
SOURCES = ("openalex", "crossref", "arxiv", "semantic_scholar", "europepmc", "huggingface")


# ---------------------------------------------------------------------------- normalization
def norm_title(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()
    t = re.sub(r"<[^>]+>", " ", t.lower())
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def is_arxiv_doi(doi: str) -> bool:
    return doi.startswith("10.48550/arxiv")


# DOI prefixes of data/model repositories that OpenAlex sometimes attaches to papers (Kaggle, Zenodo, figshare).
NON_PAPER_DOI = ("10.34740/", "10.5281/", "10.6084/")


# Semantic Scholar/OpenAlex sometimes report the arXiv subject category as the "venue".
ARXIV_CATEGORY_NAMES = {"Computer Vision and Pattern Recognition", "Machine Learning", "Artificial Intelligence",
                        "Image and Video Processing", "Computation and Language", "Robotics", "Multimedia"}


def is_publication_doi(doi: str) -> bool:
    return bool(doi) and not is_arxiv_doi(doi) and not doi.startswith(NON_PAPER_DOI)


# ---------------------------------------------------------------------------- harvest
def build_queries(cfg: dict) -> list[str]:
    return [f"{m} AND {t}" for m, t in itertools.product(cfg["query_terms"]["method"], cfg["query_terms"]["task"])]


async def run_harvest(cfg: dict, logger=None, use_cache: bool = True) -> tuple[list[dict], dict]:
    y0, y1, lim = cfg["year_from"], cfg["year_to"], cfg["per_query_limit"]
    queries = build_queries(cfg)
    async with aiohttp.ClientSession() as session:
        h = Harvester(cfg, session, logger, use_cache, relevant_fn=record_relevant)
        tasks, labels = [], []
        skipped: dict[str, int] = defaultdict(int)
        s2_terms = set(cfg.get("semantic_scholar_task_terms", []))
        for q in queries:
            for src in SOURCES:
                # Unauthenticated Semantic Scholar shares a global rate limit; restrict it to the core task
                # terms unless an API key is configured.
                if src == "semantic_scholar" and not h.s2_key and s2_terms and q.split(" AND ")[1] not in s2_terms:
                    continue
                # A source excluded from live querying (Semantic Scholar, PI decision 2026-11-30) contributes only
                # responses already cached; uncached queries are skipped by design, not counted as errors.
                if src == "semantic_scholar" and src in cfg.get("cache_only_sources", []) and not h.is_cached(
                        src, "https://api.semanticscholar.org/graph/v1/paper/search",
                        {"query": q, "year": f"{y0}-{y1}", "limit": min(lim, 100), "fields": h.S2_FIELDS}):
                    skipped[src] += 1
                    continue
                tasks.append(getattr(h, src)(q, y0, y1, lim))
                labels.append((src, q))
        results = list(await asyncio.gather(*tasks, return_exceptions=True))
        # Fallback for queries a failing source could not answer: reuse the cached v1 single-page response (if any).
        fb_cfg = {**cfg, "pagination": {"enabled": False}, "cache_only_sources": list(SOURCES)}
        fb = Harvester(fb_cfg, session, logger, True)
        fallback = defaultdict(int)
        for i, ((src, q), res) in enumerate(zip(labels, results)):
            if isinstance(res, BaseException):
                try:
                    results[i] = await getattr(fb, src)(q, y0, y1, lim)
                    fallback[src] += 1
                except Exception:  # noqa: BLE001
                    pass
    records, errors = [], defaultdict(list)
    for (src, q), res in zip(labels, results):
        if isinstance(res, BaseException):
            errors[src].append(f"{q}: {type(res).__name__}: {str(res)[:160]}")
            continue
        records.extend(res)
    stats = {"queries": len(queries), "requests": len(tasks), "per_source": h.stats,
             "errors": {k: len(v) for k, v in errors.items()}, "error_samples": {k: v[:3] for k, v in errors.items()},
             "skipped_by_design": dict(skipped), "degraded_sources": h.degraded,
             "fallback_to_v1_cache": dict(fallback), "pagination": cfg.get("pagination", {}), "page_log": h.page_log}
    return records, stats


async def verify_seeds(cfg: dict, logger=None, use_cache: bool = True) -> list[dict]:
    """Verify each seed paper: accept only API-returned titles with similarity >= 0.90."""
    seeds = cfg["seed_papers"]
    async with aiohttp.ClientSession() as session:
        h = Harvester(cfg, session, logger, use_cache)
        arx_ids = [s["arxiv"] for s in seeds if s.get("arxiv")]
        arx_recs = []
        for i in range(0, len(arx_ids), 10):
            arx_recs += await h.arxiv_ids(arx_ids[i : i + 10])
        jobs = []
        for s in seeds:  # OpenAlex + Crossref (title) + Crossref (DOI hint, if any); S2 is used in the bulk harvest only
            jobs.append(h.openalex_title(s["title"]))
            jobs.append(h.crossref_title(s["title"]))
            jobs.append(h.crossref_doi(s["doi"]) if s.get("doi") else asyncio.sleep(0, result=[]))
        res = await asyncio.gather(*jobs, return_exceptions=True)
    out = []
    for i, s in enumerate(seeds):
        cands = [r for r in arx_recs if s.get("arxiv") and r["arxiv_id"] == s["arxiv"]]
        for rr in res[3 * i : 3 * i + 3]:
            if not isinstance(rr, BaseException):
                cands += rr
        matched = [c for c in cands if title_similarity(c["title"], s["title"]) >= 0.90]
        v = {"key": s["key"], "short": s["short"], "expected_title": s["title"], "verified": bool(matched),
             "sources": sorted({c["source"] for c in matched}), "records": matched}
        if not matched:
            v["best_candidates"] = sorted(((round(title_similarity(c["title"], s["title"]), 3), c["title"], c["source"]) for c in cands), reverse=True)[:3]
        out.append(v)
    return out


# ---------------------------------------------------------------------------- dedup
class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def dedup(records: list[dict]) -> tuple[list[dict], dict]:
    """Three-tier dedup: (1) DOI, (2) arXiv ID, (3) normalized title. Returns merged works + tier stats."""
    n = len(records)
    uf = _UF(n)
    tiers = {"doi": 0, "arxiv": 0, "title": 0}
    for tier, keyf in (
        ("doi", lambda r: r["doi"] if r["doi"] and not is_arxiv_doi(r["doi"]) else ""),
        ("arxiv", lambda r: r["arxiv_id"] or arxiv_from_any(r["doi"])),
        ("title", lambda r: norm_title(r["title"]) if len(norm_title(r["title"])) > 15 else ""),
    ):
        first: dict[str, int] = {}
        for i, r in enumerate(records):
            k = keyf(r)
            if not k:
                continue
            if k in first:
                if uf.find(first[k]) != uf.find(i):
                    tiers[tier] += 1
                uf.union(first[k], i)
            else:
                first[k] = i
    groups: dict[int, list[dict]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[uf.find(i)].append(r)
    works = [merge_group(g) for g in groups.values()]
    return works, {"input_records": n, "unique_works": len(works), "merges_by_tier": tiers}


def merge_group(g: list[dict]) -> dict:
    def pick(field, pref=None):
        vals = [r[field] for r in g if r.get(field)]
        if pref:
            vals = sorted(vals, key=pref)
        return vals[0] if vals else ("" if field != "year" else None)

    dois = [r["doi"] for r in g if r["doi"]]
    pub_doi = next((d for d in dois if is_publication_doi(d)), "")
    pub_rec = next((r for r in g if r["doi"] == pub_doi), None) if pub_doi else None
    arx = next((r["arxiv_id"] for r in g if r["arxiv_id"]), "") or next((arxiv_from_any(d) for d in dois if arxiv_from_any(d)), "")
    # Prefer titles from arXiv/S2 (cleanest casing), then others.
    order = {"arxiv": 0, "semantic_scholar": 1, "openalex": 2, "crossref": 3, "huggingface": 4, "europepmc": 5}
    gs = sorted(g, key=lambda r: order.get(r["source"], 9))
    venues = [r["venue"] for r in gs if r["venue"] and "arxiv" not in r["venue"].lower() and r["venue"] != "Kaggle"
              and r["venue"].strip() not in ARXIV_CATEGORY_NAMES]
    comment = next((r.get("comment") for r in g if r.get("comment")), "")
    acc = re.search(r"(?:accepted|to appear|published)\s+(?:to|at|in|by|for)\s+(?:the\s+)?([A-Z][A-Za-z\- ]*\d{4})", comment or "", re.I)
    if acc and not pub_doi:
        venues.insert(0, acc.group(1).strip())
    if pub_rec is not None and pub_rec["venue"]:
        venues.insert(0, pub_rec["venue"])
    years = [r["year"] for r in g if r["year"]]
    venue_rec = pub_rec or next((r for r in gs if venues and r["venue"] == venues[0]), None)
    year = venue_rec["year"] if venue_rec is not None and venue_rec["year"] else (min(years) if years else None)
    return {
        "title": gs[0]["title"] or pick("title"),
        "authors": max((r["authors"] for r in gs), key=len),
        "year": year,
        "venue": venues[0].split("/")[0].strip() if venues else ("arXiv" if arx else ""),
        "doi": pub_doi or (f"10.48550/arxiv.{arx}" if arx else ""),
        "arxiv_id": arx,
        "abstract": max((r["abstract"] for r in g), key=len),
        "citations": max([r["citations"] for r in g if r["citations"] is not None], default=None),
        "pdf_url": next((r["pdf_url"] for r in gs if r["pdf_url"]), ""),
        "url": next((r["url"] for r in gs if r["url"]), ""),
        "sources": sorted({r["source"] for r in g}),
        "n_hits": len(g),
        "queries": sorted({r["query"] for r in g})[:20],
        "comment": next((r.get("comment") for r in g if r.get("comment")), ""),
    }


# ---------------------------------------------------------------------------- scoring
TERMS = {
    "anomaly": r"anomal|defect|outlier|novelty",
    "industrial": r"industr|mvtec|visa\b|manufactur|inspection|surface defect|real-iad",
    "fewshot": r"few[- ]shot|zero[- ]shot|\b\d[- ]shot|one[- ]shot|training[- ]free",
    "foundation": r"dinov2|dinov3|\bdino\b|foundation model|vision transformer|\bvit\b|\bclip\b|\bsam\b",
    "memory": r"memory bank|patchcore|coreset|nearest[- ]neighbo|k-?nn|prototype",
    "localization": r"locali[sz]ation|segmentation|pixel[- ]level",
}


def record_relevant(rec: dict) -> bool:
    """Relevance rule of ``score_work`` applied to one raw record (used as the pagination stopping rule)."""
    text = f"{rec.get('title') or ''} {rec.get('abstract') or ''}".lower()
    f = {k: bool(re.search(v, text)) for k, v in TERMS.items()}
    return f["anomaly"] and f["industrial"] and (f["fewshot"] or f["foundation"] or f["memory"])


def score_work(w: dict) -> dict:
    text = f"{w['title']} {w['abstract']}".lower()
    flags = {k: bool(re.search(v, text)) for k, v in TERMS.items()}
    if not flags["anomaly"]:
        return {**flags, "score": 0.0, "relevant": False}
    s = 2.0 * flags["industrial"] + 3.0 * flags["fewshot"] + 3.0 * flags["foundation"] + 2.0 * flags["memory"] + 1.0 * flags["localization"]
    s += 3.0 * bool(re.search(r"dinov2|anomalydino", text))
    s += {2026: 2.0, 2025: 1.5, 2024: 1.0}.get(w["year"] or 0, 0.0)
    s += 0.6 * math.log1p(w["citations"] or 0)
    s += 0.5 * math.log1p(w["n_hits"]) + 0.3 * len(w["sources"])
    return {**flags, "score": round(s, 3), "relevant": flags["industrial"] and (flags["fewshot"] or flags["foundation"] or flags["memory"])}


# ---------------------------------------------------------------------------- full text
async def download_pdfs(works: list[dict], cfg: dict, logger=None) -> dict[str, str]:
    out: dict[str, str] = {}
    async with aiohttp.ClientSession() as session:
        for w in works:
            aid = w["arxiv_id"]
            if not aid:
                continue
            dst = LIT / "fulltext" / f"{aid}.pdf"
            if dst.exists() and dst.stat().st_size > 10_000:
                out[aid] = str(dst)
                continue
            await asyncio.sleep(3.1)
            try:
                async with session.get(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": cfg["user_agent"]},
                                       timeout=aiohttp.ClientTimeout(total=180)) as r:
                    r.raise_for_status()
                    data = await r.read()
                if not data.startswith(b"%PDF"):
                    raise ValueError("not a PDF")
                atomic_write_bytes(dst, data)
                out[aid] = str(dst)
                if logger:
                    logger.info(f"downloaded {aid} ({len(data) / 1e6:.1f} MB)")
            except Exception as e:  # noqa: BLE001
                if logger:
                    logger.warning(f"PDF download failed for {aid}: {e}")
    return out


SHOT_PAT = re.compile(r"(\b[1248][- ]?shot|k\s*=\s*[1248]\b|few-shot)", re.I)
METRIC_PAT = re.compile(r"auroc|aupro|pro\b|i-auroc|p-auroc|auc", re.I)


def mine_pdf(pdf_path: str, aid: str) -> dict:
    """Extract page texts and candidate table snippets mentioning shots and metrics."""
    import pymupdf as fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    pages = [p.get_text("text") for p in doc]
    snippets = []
    for pno, txt in enumerate(pages, start=1):
        for m in re.finditer(r"(Table\s+\d+[.:][^\n]{0,400})", txt):
            cap = m.group(1)
            window = txt[m.start(): m.start() + 2500]
            if SHOT_PAT.search(window) and METRIC_PAT.search(window):
                snippets.append({"page": pno, "caption": re.sub(r"\s+", " ", cap)[:400], "window": window})
    atomic_write_json(LIT / "fulltext" / f"{aid}.pages.json", {"arxiv_id": aid, "n_pages": len(pages), "pages": pages})
    return {"arxiv_id": aid, "n_pages": len(pages), "table_snippets": snippets}
