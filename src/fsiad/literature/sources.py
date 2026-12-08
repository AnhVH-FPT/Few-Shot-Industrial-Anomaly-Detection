"""Async clients for six open scholarly APIs, normalized to a common record schema.

Every HTTP response is cached on disk (``literature/raw/<source>/<sha1>.json``)
before parsing, so ``--auto-resume`` never re-issues a completed request.
Errors are isolated per request: callers gather with ``return_exceptions=True``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import aiohttp

from ..utils.atomic_io import atomic_write_text
from ..utils.paths import LIT_RAW

RAW_DIR = LIT_RAW


class SourceDegraded(RuntimeError):
    """Raised for uncached requests to a source that the circuit breaker has switched off."""
ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def empty_record(source: str) -> dict[str, Any]:
    return {"source": source, "title": "", "authors": [], "year": None, "venue": "", "doi": "", "arxiv_id": "",
            "abstract": "", "citations": None, "url": "", "pdf_url": "", "ids": {}, "query": ""}


def norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    d = doi.strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    # arXiv DataCite DOIs carry the arXiv id
    return d


def arxiv_from_any(*vals: str | None) -> str:
    for v in vals:
        if not v:
            continue
        m = re.search(r"arxiv[.:/ ]*(?:abs/|pdf/)?(\d{4}\.\d{4,5})", v, re.I) or re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", v, re.I)
        if m:
            return m.group(1)
    return ""


@dataclass
class Throttle:
    concurrency: int
    min_interval: float

    def __post_init__(self):
        self.sem = asyncio.Semaphore(self.concurrency)
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def wait_turn(self) -> None:
        async with self._lock:
            delta = time.monotonic() - self._last
            if delta < self.min_interval:
                await asyncio.sleep(self.min_interval - delta)
            self._last = time.monotonic()


class Harvester:
    def __init__(self, cfg: dict, session: aiohttp.ClientSession, logger=None, use_cache: bool = True,
                 relevant_fn=None):
        self.cfg = cfg
        self.relevant_fn = relevant_fn          # record -> bool, used as the pagination stopping rule
        self.page_log: list[dict] = []          # one entry per paginated (source, query)
        self.session = session
        self.log = logger
        self.use_cache = use_cache
        self.throttles = {k: Throttle(v["concurrency"], v["min_interval"]) for k, v in cfg["sources"].items()}
        self.s2_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or os.environ.get("S2_API_KEY")
        self.openalex_key = os.environ.get("OPENALEX_API_KEY")
        self.stats: dict[str, dict[str, int]] = {k: {"ok": 0, "cached": 0, "err": 0} for k in cfg["sources"]}
        # Circuit breaker: a source that fails `threshold` requests in a row is skipped for the rest of the run.
        br = cfg.get("circuit_breaker") or {}
        self.br_threshold = int(br.get("consecutive_failures", 3))
        self.br_max_wait = float(br.get("max_retry_wait_s", 30))
        self.br_retries = int(br.get("retries", 2))
        self.consec_fail: dict[str, int] = {k: 0 for k in cfg["sources"]}
        self.degraded: dict[str, str] = {}
        self.br_budget = float(br.get("source_time_budget_s", 480))   # wall-clock budget per run for new requests
        self.t_start = time.monotonic()

    def is_cached(self, source: str, url: str, params: dict | None = None) -> bool:
        full = url + ("?" + urlencode(params, doseq=True) if params else "")
        return (RAW_DIR / source / f"{hashlib.sha1(full.encode('utf-8')).hexdigest()}.json").exists()

    # ------------------------------------------------------------------ pagination
    @property
    def _pg(self) -> dict:
        return self.cfg.get("pagination") or {}

    def _paged(self, source: str) -> bool:
        return bool(self._pg.get("enabled")) and source in (self._pg.get("page_size") or {})

    async def _paginate(self, source: str, query: str, fetch_page) -> list[dict]:
        """Page through results until exhausted, a page holds no relevant record, or the per-query cap.

        ``fetch_page(cursor) -> (records, next_cursor, total)``; ``cursor`` is None for the first page.
        The stopping reason of every (source, query) is logged in ``self.page_log``.
        """
        cap = int(self._pg.get("max_records_per_query", 1000))
        out, cursor, pages, reason, total = [], None, 0, "cap", None
        while True:
            try:
                recs, cursor, total = await fetch_page(cursor)
            except Exception:  # noqa: BLE001 - later pages: keep what was retrieved, record why paging stopped
                if pages == 0:
                    raise
                reason = "source_failed"
                break
            pages += 1
            out += recs
            if not recs or cursor is None or (total is not None and len(out) >= total):
                reason = "exhausted"
                break
            if self.relevant_fn and self._pg.get("stop_when_page_has_no_relevant", True) \
                    and not any(self.relevant_fn(r) for r in recs):
                reason = "no_relevant_on_page"
                break
            if len(out) >= cap:
                break
        self.page_log.append({"source": source, "query": query, "records": len(out), "pages": pages,
                              "total_reported": total, "stop": reason})
        return out

    async def fetch(self, source: str, url: str, params: dict | None = None, headers: dict | None = None,
                    retries: int = 4, as_text: bool = True) -> str:
        full = url + ("?" + urlencode(params, doseq=True) if params else "")
        key = hashlib.sha1(full.encode("utf-8")).hexdigest()
        cache = RAW_DIR / source / f"{key}.json"
        if self.use_cache and cache.exists():
            self.stats[source]["cached"] += 1
            return json.loads(cache.read_text(encoding="utf-8"))["body"]
        if source in self.cfg.get("cache_only_sources", []):
            raise RuntimeError(f"{source} in cache-only mode and request not cached")
        if source not in self.degraded and time.monotonic() - self.t_start > self.br_budget:
            self.degraded[source] = f"time budget of {self.br_budget:.0f} s exceeded"
            if self.log:
                self.log.warning(f"circuit breaker: {source} exceeded the time budget; skipping it")
        if source in self.degraded:
            raise SourceDegraded(f"{source} switched off by circuit breaker: {self.degraded[source]}")
        retries = min(retries, self.br_retries)
        th = self.throttles[source]
        hdr = {"User-Agent": self.cfg["user_agent"], **(headers or {})}
        delay = 2.0
        async with th.sem:
            for attempt in range(retries + 1):
                await th.wait_turn()
                try:
                    async with self.session.get(full, headers=hdr, timeout=aiohttp.ClientTimeout(total=30, sock_read=20)) as r:
                        if r.status in (429, 500, 502, 503, 504) and attempt < retries:
                            ra = r.headers.get("Retry-After")
                            wait = float(ra) if ra and ra.isdigit() else delay + random.random()
                            await asyncio.sleep(min(wait, self.br_max_wait))
                            delay *= 2
                            continue
                        r.raise_for_status()
                        body = await r.text()
                        break
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    if attempt >= retries:
                        self.stats[source]["err"] += 1
                        self.consec_fail[source] += 1
                        if self.consec_fail[source] >= self.br_threshold and source not in self.degraded:
                            self.degraded[source] = f"{self.consec_fail[source]} consecutive failures ({type(e).__name__})"
                            if self.log:
                                self.log.warning(f"circuit breaker: skipping {source} for the rest of the run")
                        raise
                    await asyncio.sleep(delay + random.random())
                    delay *= 2
        atomic_write_text(cache, json.dumps({"url": full, "t": time.time(), "body": body}))
        self.stats[source]["ok"] += 1
        self.consec_fail[source] = 0
        return body

    # ------------------------------------------------------------------ OpenAlex
    async def openalex(self, query: str, y0: int, y1: int, limit: int) -> list[dict]:
        params = {"search": query, "filter": f"from_publication_date:{y0}-01-01,to_publication_date:{y1}-12-31",
                  "per-page": min(limit, 200)}
        if self.openalex_key:
            params["api_key"] = self.openalex_key
        if not self._paged("openalex"):
            data = json.loads(await self.fetch("openalex", "https://api.openalex.org/works", params))
            return [self._openalex_rec(w, query) for w in data.get("results", [])]
        size = self._pg["page_size"]["openalex"]

        async def page(cur):
            n = cur or 1
            data = json.loads(await self.fetch("openalex", "https://api.openalex.org/works",
                                               {**params, "per-page": size, "page": n}))
            recs = [self._openalex_rec(w, query) for w in data.get("results", [])]
            return recs, n + 1, (data.get("meta") or {}).get("count")
        return await self._paginate("openalex", query, page)

    async def openalex_title(self, title: str) -> list[dict]:
        params = {"filter": f"title.search:{re.sub(r'[,:|]', ' ', title)}", "per-page": 5}
        data = json.loads(await self.fetch("openalex", "https://api.openalex.org/works", params))
        return [self._openalex_rec(w, "seed:" + title) for w in data.get("results", [])]

    @staticmethod
    def _openalex_rec(w: dict, query: str) -> dict:
        rec = empty_record("openalex")
        rec["title"] = w.get("title") or ""
        rec["authors"] = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")]
        rec["year"] = w.get("publication_year")
        loc = w.get("primary_location") or {}
        rec["venue"] = ((loc.get("source") or {}).get("display_name")) or ""
        rec["doi"] = norm_doi(w.get("doi"))
        locs = [l.get("landing_page_url") or "" for l in w.get("locations", [])]
        rec["arxiv_id"] = arxiv_from_any(rec["doi"], *locs)
        inv = w.get("abstract_inverted_index") or {}
        if inv:
            pos = sorted((p, word) for word, ps in inv.items() for p in ps)
            rec["abstract"] = " ".join(word for _, word in pos)
        rec["citations"] = w.get("cited_by_count")
        rec["url"] = w.get("id", "")
        oa = w.get("best_oa_location") or {}
        rec["pdf_url"] = oa.get("pdf_url") or ""
        rec["ids"] = {"openalex": w.get("id", "")}
        rec["type"] = w.get("type")
        rec["query"] = query
        return rec

    # ------------------------------------------------------------------ Crossref
    async def crossref(self, query: str, y0: int, y1: int, limit: int) -> list[dict]:
        params = {"query.bibliographic": query, "filter": f"from-pub-date:{y0}-01-01,until-pub-date:{y1}-12-31",
                  "rows": min(limit, 100), "select": "DOI,title,author,issued,container-title,is-referenced-by-count,abstract,type,URL"}
        if not self._paged("crossref"):
            data = json.loads(await self.fetch("crossref", "https://api.crossref.org/works", params))
            return [self._crossref_rec(it, query) for it in data.get("message", {}).get("items", [])]
        size = self._pg["page_size"]["crossref"]

        async def page(cur):
            off = cur or 0
            data = json.loads(await self.fetch("crossref", "https://api.crossref.org/works",
                                               {**params, "rows": size, "offset": off}))
            msg = data.get("message", {})
            return [self._crossref_rec(it, query) for it in msg.get("items", [])], off + size, msg.get("total-results")
        return await self._paginate("crossref", query, page)

    async def crossref_title(self, title: str) -> list[dict]:
        params = {"query.bibliographic": title, "rows": 5,
                  "select": "DOI,title,author,issued,container-title,is-referenced-by-count,type,URL"}
        data = json.loads(await self.fetch("crossref", "https://api.crossref.org/works", params))
        return [self._crossref_rec(it, "seed:" + title) for it in data.get("message", {}).get("items", [])]

    async def crossref_doi(self, doi: str) -> list[dict]:
        data = json.loads(await self.fetch("crossref", f"https://api.crossref.org/works/{doi}"))
        return [self._crossref_rec(data["message"], "seed-doi:" + doi)]

    @staticmethod
    def _crossref_rec(it: dict, query: str) -> dict:
        rec = empty_record("crossref")
        rec["title"] = (it.get("title") or [""])[0]
        rec["authors"] = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in it.get("author", [])]
        parts = (it.get("issued") or {}).get("date-parts") or [[None]]
        rec["year"] = parts[0][0]
        rec["venue"] = (it.get("container-title") or [""])[0]
        rec["doi"] = norm_doi(it.get("DOI"))
        rec["arxiv_id"] = arxiv_from_any(rec["doi"])
        rec["abstract"] = re.sub(r"<[^>]+>", " ", it.get("abstract") or "").strip()
        rec["citations"] = it.get("is-referenced-by-count")
        rec["url"] = it.get("URL", "")
        rec["type"] = it.get("type")
        rec["query"] = query
        return rec

    # ------------------------------------------------------------------ arXiv
    async def arxiv(self, query: str, y0: int, y1: int, limit: int) -> list[dict]:
        terms = [t.strip() for t in query.split(" AND ")]
        q = " AND ".join(f'all:"{t}"' for t in terms) + f" AND submittedDate:[{y0}01010000 TO {y1}12312359]"
        if not self._paged("arxiv"):
            params = {"search_query": q, "start": 0, "max_results": limit, "sortBy": "relevance"}
            return self._arxiv_parse(await self.fetch("arxiv", "https://export.arxiv.org/api/query", params), query)
        size = self._pg["page_size"]["arxiv"]

        async def page(cur):
            start = cur or 0
            xml_text = await self.fetch("arxiv", "https://export.arxiv.org/api/query",
                                        {"search_query": q, "start": start, "max_results": size, "sortBy": "relevance"})
            m = re.search(r"<opensearch:totalResults[^>]*>(\d+)<", xml_text)
            return self._arxiv_parse(xml_text, query), start + size, int(m.group(1)) if m else None
        return await self._paginate("arxiv", query, page)

    async def arxiv_ids(self, ids: list[str]) -> list[dict]:
        params = {"id_list": ",".join(ids), "max_results": len(ids)}
        return self._arxiv_parse(await self.fetch("arxiv", "https://export.arxiv.org/api/query", params), "seed-ids")

    @staticmethod
    def _arxiv_parse(xml_text: str, query: str) -> list[dict]:
        ns = {"a": "http://www.w3.org/2005/Atom", "ax": "http://arxiv.org/schemas/atom"}
        root = ET.fromstring(xml_text)
        out = []
        for e in root.findall("a:entry", ns):
            rec = empty_record("arxiv")
            rec["title"] = re.sub(r"\s+", " ", e.findtext("a:title", "", ns)).strip()
            rec["authors"] = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)]
            pub = e.findtext("a:published", "", ns)
            rec["year"] = int(pub[:4]) if pub else None
            m = ARXIV_ID_RE.search(e.findtext("a:id", "", ns))
            rec["arxiv_id"] = m.group(1) if m else ""
            rec["doi"] = norm_doi(e.findtext("ax:doi", "", ns))
            rec["venue"] = (e.findtext("ax:journal_ref", "", ns) or "").strip()
            rec["comment"] = (e.findtext("ax:comment", "", ns) or "").strip()
            rec["abstract"] = re.sub(r"\s+", " ", e.findtext("a:summary", "", ns)).strip()
            rec["url"] = f"https://arxiv.org/abs/{rec['arxiv_id']}" if rec["arxiv_id"] else ""
            rec["pdf_url"] = f"https://arxiv.org/pdf/{rec['arxiv_id']}" if rec["arxiv_id"] else ""
            rec["published"] = pub
            rec["query"] = query
            if rec["title"] and rec["title"] != "Error":
                out.append(rec)
        return out

    # ------------------------------------------------------------------ Semantic Scholar
    S2_FIELDS = "title,authors,year,venue,externalIds,abstract,citationCount,url,openAccessPdf,publicationVenue"

    async def semantic_scholar(self, query: str, y0: int, y1: int, limit: int) -> list[dict]:
        params = {"query": query, "year": f"{y0}-{y1}", "limit": min(limit, 100), "fields": self.S2_FIELDS}
        hdr = {"x-api-key": self.s2_key} if self.s2_key else None
        data = json.loads(await self.fetch("semantic_scholar", "https://api.semanticscholar.org/graph/v1/paper/search", params, hdr, retries=6))
        return [self._s2_rec(p, query) for p in data.get("data", []) or []]

    async def s2_arxiv(self, arxiv_id: str) -> list[dict]:
        hdr = {"x-api-key": self.s2_key} if self.s2_key else None
        data = json.loads(await self.fetch("semantic_scholar", f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}",
                                           {"fields": self.S2_FIELDS}, hdr))
        return [self._s2_rec(data, "seed-arxiv:" + arxiv_id)]

    @staticmethod
    def _s2_rec(p: dict, query: str) -> dict:
        rec = empty_record("semantic_scholar")
        rec["title"] = p.get("title") or ""
        rec["authors"] = [a.get("name", "") for a in p.get("authors") or []]
        rec["year"] = p.get("year")
        rec["venue"] = p.get("venue") or ""
        ext = p.get("externalIds") or {}
        rec["doi"] = norm_doi(ext.get("DOI"))
        rec["arxiv_id"] = ext.get("ArXiv") or ""
        rec["abstract"] = p.get("abstract") or ""
        rec["citations"] = p.get("citationCount")
        rec["url"] = p.get("url") or ""
        rec["pdf_url"] = (p.get("openAccessPdf") or {}).get("url") or ""
        rec["ids"] = {"s2": p.get("paperId", "")}
        rec["query"] = query
        return rec

    # ------------------------------------------------------------------ Europe PMC
    async def europepmc(self, query: str, y0: int, y1: int, limit: int) -> list[dict]:
        terms = " AND ".join(f'"{t.strip()}"' for t in query.split(" AND "))
        params = {"query": f"({terms}) AND PUB_YEAR:[{y0} TO {y1}]", "format": "json", "pageSize": min(limit, 100), "resultType": "core"}
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        if not self._paged("europepmc"):
            return self._epmc_parse(json.loads(await self.fetch("europepmc", url, params)), query)
        size = self._pg["page_size"]["europepmc"]

        async def page(cur):
            data = json.loads(await self.fetch("europepmc", url, {**params, "pageSize": size, "cursorMark": cur or "*"}))
            nxt = data.get("nextCursorMark")
            return self._epmc_parse(data, query), (nxt if nxt and nxt != (cur or "*") else None), data.get("hitCount")
        return await self._paginate("europepmc", query, page)

    @staticmethod
    def _epmc_parse(data: dict, query: str) -> list[dict]:
        out = []
        for r in data.get("resultList", {}).get("result", []):
            rec = empty_record("europepmc")
            rec["title"] = (r.get("title") or "").rstrip(".")
            rec["authors"] = [a.get("fullName", "") for a in (r.get("authorList") or {}).get("author", [])]
            rec["year"] = int(r["pubYear"]) if r.get("pubYear") else None
            rec["venue"] = (r.get("journalInfo") or {}).get("journal", {}).get("title", "") or r.get("bookOrReportDetails", {}).get("publisher", "")
            rec["doi"] = norm_doi(r.get("doi"))
            rec["arxiv_id"] = arxiv_from_any(rec["doi"])
            rec["abstract"] = re.sub(r"<[^>]+>", " ", r.get("abstractText") or "")
            rec["citations"] = r.get("citedByCount")
            rec["url"] = f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}"
            for u in (r.get("fullTextUrlList") or {}).get("fullTextUrl", []):
                if u.get("documentStyle") == "pdf" and u.get("availabilityCode") == "OA":
                    rec["pdf_url"] = u.get("url", "")
            rec["query"] = query
            out.append(rec)
        return out

    # ------------------------------------------------------------------ Hugging Face Papers
    async def huggingface(self, query: str, y0: int, y1: int, limit: int) -> list[dict]:
        data = json.loads(await self.fetch("huggingface", "https://huggingface.co/api/papers/search", {"q": query.replace(" AND ", " ")}))
        out = []
        for item in data[:limit] if isinstance(data, list) else []:
            p = item.get("paper", item)
            rec = empty_record("huggingface")
            rec["title"] = re.sub(r"\s+", " ", p.get("title") or "").strip()
            rec["authors"] = [a.get("name", "") for a in p.get("authors") or []]
            pub = p.get("publishedAt") or ""
            rec["year"] = int(pub[:4]) if pub[:4].isdigit() else None
            rec["arxiv_id"] = p.get("id") if ARXIV_ID_RE.fullmatch(p.get("id") or "") else ""
            rec["abstract"] = p.get("summary") or ""
            rec["url"] = f"https://huggingface.co/papers/{p.get('id')}"
            rec["pdf_url"] = f"https://arxiv.org/pdf/{rec['arxiv_id']}" if rec["arxiv_id"] else ""
            rec["query"] = query
            if rec["year"] is None or y0 <= rec["year"] <= y1:
                out.append(rec)
        return out
