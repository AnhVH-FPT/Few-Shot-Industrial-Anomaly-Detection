"""Verify the works that the manuscript cites and store their complete bibliographic records.

    python scripts/literature/verify_paper_works.py [--auto-resume]

1. Every work of configs/literature/paper_works.yaml is fetched by identifier (Crossref, arXiv or OpenAlex). It counts as verified only
   if the title of the record matches the expected title. Result: research/literature/processed/paper_verification.json.
2. For every registered work with a DOI, the Crossref record (venue, volume, issue, pages, publisher) is stored in
   research/literature/processed/crossref_records.json. ``fsiad.literature.bibtex`` takes these fields from there.
With --auto-resume, records that are already stored are not requested again.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request

import _bootstrap  # noqa: F401

from fsiad.literature.bibtex import CROSSREF, PAPER_WORKS, load_registry
from fsiad.literature.pipeline import title_similarity
from fsiad.literature.sources import empty_record
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_LITERATURE

AGENT = {"User-Agent": "literature-check/1.0"}


def get(url: str) -> str:
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=40).read().decode("utf-8")
        except Exception:  # noqa: BLE001 - retry any network error, raise the last one
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def clean(s: str) -> str:
    return " ".join(html.unescape(html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).split())


def crossref(doi: str) -> dict:
    m = json.loads(get(f"https://api.crossref.org/works/{doi}"))["message"]
    return {"doi": doi, "title": clean((m.get("title") or [""])[0]), "type": m.get("type"), "container": [clean(c) for c in m.get("container-title") or []],
            "short_container": m.get("short-container-title") or [], "volume": m.get("volume"), "issue": m.get("issue"), "page": m.get("page"),
            "article_number": m.get("article-number"), "publisher": m.get("publisher"), "year": (m.get("published-print") or m.get("issued") or {}).get("date-parts", [[None]])[0][0],
            "authors": [{"family": a.get("family") or a.get("name", ""), "given": a.get("given", "")} for a in m.get("author") or []]}


def record(ident: str) -> dict:
    kind, _, val = ident.partition(":")
    r = empty_record(kind)
    if kind == "doi":
        c = crossref(val)
        r.update(source="crossref", title=c["title"], authors=[f"{a['given']} {a['family']}".strip() for a in c["authors"]], year=c["year"],
                 venue=c["container"][-1] if c["container"] else "", doi=val, url=f"https://doi.org/{val}")
    elif kind == "arxiv":
        e = re.search(r"<entry>(.*?)</entry>", get(f"https://export.arxiv.org/api/query?id_list={val}"), re.S)[1]
        r.update(source="arxiv", title=clean(re.search(r"<title>(.*?)</title>", e, re.S)[1]), authors=[clean(a) for a in re.findall(r"<name>(.*?)</name>", e)],
                 year=int(re.search(r"<published>(\d{4})", e)[1]), venue="arXiv", arxiv_id=val, url=f"https://arxiv.org/abs/{val}")
        time.sleep(3)
    elif kind == "openalex":
        w = json.loads(get(f"https://api.openalex.org/works/{val}"))
        b = w["biblio"]
        r.update(source="openalex", title=w["title"], authors=[a["author"]["display_name"] for a in w["authorships"]], year=w["publication_year"],
                 venue=w["primary_location"]["source"]["display_name"], url=w["id"], ids={"openalex": val},
                 biblio={"volume": b["volume"], "issue": b["issue"], "page": f"{b['first_page']}-{b['last_page']}"})
    else:
        raise ValueError(ident)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("verify_paper_works")
    have = {w["key"]: w for w in (read_json(PAPER_WORKS, default=[]) or [])} if args.auto_resume else {}
    out = []
    for w in load_config(CONFIG_LITERATURE / "paper_works.yaml")["works"]:
        if w["key"] in have and have[w["key"]]["verified"] and have[w["key"]]["id"] == w["id"]:
            out.append({**have[w["key"]], "published": w.get("published")})
            continue
        rec = record(w["id"])
        sim = title_similarity(rec["title"], w["title"])
        out.append({"key": w["key"], "id": w["id"], "expected_title": w["title"], "title_similarity": round(sim, 3), "verified": sim >= 0.9, "record": rec, "published": w.get("published")})
        log.info(f"{w['key']}: {rec['title'][:80]!r} similarity {sim:.2f}")
        time.sleep(0.3)
    atomic_write_json(PAPER_WORKS, out)
    bad = [w["key"] for w in out if not w["verified"]]
    store = (read_json(CROSSREF, default={}) or {}) if args.auto_resume else {}
    for key, w in load_registry().items():
        doi = (w.get("doi") or "").lower()
        if not doi or doi.startswith("10.48550") or doi in store:
            continue
        try:
            store[doi] = crossref(doi)
        except Exception as e:  # noqa: BLE001 - a DOI unknown to Crossref keeps the harvested metadata
            log.warning(f"{key}: no Crossref record for {doi} ({e})")
        time.sleep(0.2)
    atomic_write_json(CROSSREF, store)
    log.info(f"{len(out) - len(bad)}/{len(out)} paper works verified; {len(store)} Crossref records; unverified: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
