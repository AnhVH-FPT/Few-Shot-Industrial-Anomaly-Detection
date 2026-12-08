"""Citation registry, author-year labels and BibTeX export restricted to cited, API-verified works.

The registry ``literature/curated/citation_registry.json`` maps a citation key to an
identifier (``arxiv:<id>`` or ``doi:<doi>``) of a work present in the verified pool
(``literature/processed/works_dedup.json`` or ``seed_verification.json``). Nothing
outside that pool can receive a key, so no citation can be fabricated.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from ..utils.atomic_io import atomic_write_text, read_json
from ..utils.paths import LIT_CURATED, LIT_PROCESSED
from .pipeline import is_arxiv_doi, merge_group

PROC = LIT_PROCESSED
REGISTRY = LIT_CURATED / "citation_registry.json"
PAPER_WORKS = PROC / "paper_verification.json"     # works added for the manuscript (scripts/literature/verify_paper_works.py)
CROSSREF = PROC / "crossref_records.json"           # venue, volume, issue and pages by DOI
CITE_MD = re.compile(r"\[(@[^\]]+)\]")
CITE_TEX = re.compile(r"\\cite[tp]?\*?\{([^}]+)\}")

CONF_PAT = re.compile(r"conference|proceedings|cvpr|iccv|eccv|wacv|iclr|neurips|neural information|icml|aaai|ijcai|"
                      r"pattern recognition \(|workshop|icpr|computer vision and pattern|winter conference|bmvc|acm mm|multimedia", re.I)


def load_pool() -> dict[str, dict]:
    """Index every verified work by 'arxiv:<id>' and 'doi:<doi>'."""
    pool: dict[str, dict] = {}
    works = read_json(PROC / "works_dedup.json", default=[]) or []
    for s in read_json(PROC / "seed_verification.json", default=[]) or []:
        if s["verified"]:
            works = works + [_merge_seed(s)]
    works = works + [w["record"] for w in (read_json(PAPER_WORKS, default=[]) or []) if w["verified"]]
    for w in works:
        if (w.get("ids") or {}).get("openalex") and w.get("biblio"):
            pool.setdefault(f"openalex:{w['ids']['openalex']}", w)
        if w.get("arxiv_id"):
            pool.setdefault(f"arxiv:{w['arxiv_id']}", w)
        if w.get("doi"):
            pool.setdefault(f"doi:{w['doi'].lower()}", w)
    return pool


def _merge_seed(s: dict) -> dict:
    """Merge the API records that verified a seed paper (same rules as the harvest dedup)."""
    recs = [{**r, "query": r.get("query", "")} for r in s["records"]]
    return merge_group(recs)


def load_registry() -> dict[str, dict]:
    reg = dict(read_json(REGISTRY, default={}) or {})
    for w in read_json(PAPER_WORKS, default=[]) or []:
        if w["verified"]:
            reg.setdefault(w["key"], {"id": w["id"], **(w.get("published") or {})})
    pool = load_pool()
    out = {}
    for key, ent in reg.items():
        w = pool.get(ent["id"].lower() if ent["id"].startswith("doi:") else ent["id"])
        if w is None:
            raise KeyError(f"citation key {key!r} -> {ent['id']} is not in the verified pool")
        out[key] = {**w, **{k: v for k, v in ent.items() if k in ("venue_override", "year_override", "evidence", "biblio", "series")}}
        if ent.get("authors_override"):
            out[key]["authors"] = ent["authors_override"]
    return out


def _last(name: str) -> str:
    if not name:
        return "Anon"
    if "," in name:  # "Last, First" format
        return name.split(",")[0].strip()
    return name.split()[-1]


def label(w: dict) -> str:
    a = w["authors"]
    yr = w.get("year_override") or w["year"]
    if not a:
        return f"Anon., {yr}"
    if len(a) == 1:
        return f"{_last(a[0])}, {yr}"
    if len(a) == 2:
        return f"{_last(a[0])} & {_last(a[1])}, {yr}"
    return f"{_last(a[0])} et al., {yr}"


def make_cite_formatter(registry: dict[str, dict]):
    def fmt(keys: list[str]) -> str:
        missing = [k for k in keys if k not in registry]
        if missing:
            raise KeyError(f"unregistered citation keys: {missing}")
        return "(" + "; ".join(label(registry[k]) for k in keys) + ")"

    return fmt


def cited_keys(paths: list[Path]) -> set[str]:
    keys: set[str] = set()
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        for grp in CITE_MD.findall(txt):
            keys |= {k.strip().lstrip("@") for k in grp.split(";") if k.strip().startswith("@")}
        for grp in CITE_TEX.findall(txt):
            keys |= {k.strip() for k in grp.split(",")}
    return keys


ACCENTS = {"\u0300": "`", "\u0301": "'", "\u0302": "^", "\u0303": "~", "\u0308": '"', "\u030a": "r ", "\u030c": "v ", "\u0306": "u ", "\u0327": "c ", "\u0328": "k ",
           "\u0304": "=", "\u0307": ".", "\u030b": "H "}
LETTERS = {"ı": r"{\i}", "ł": r"{\l}", "Ł": r"{\L}", "ø": r"{\o}", "Ø": r"{\O}", "ß": r"{\ss}", "æ": r"{\ae}", "å": r"{\aa}", "®": "", "™": "", "\xa0": " ", "\u2009": " "}


def _tex_escape(s: str) -> str:
    """Text for BibTeX in pure ASCII. BibTeX takes initials byte by byte, so accented letters must be written as {\\'A}."""
    s = unicodedata.normalize("NFC", s).replace("’", "'").replace("‘", "`").replace("–", "--").replace("—", "---").replace("X̄", "@XBAR@").replace("\u2010", "-")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
    out = []
    for ch in s:
        d = unicodedata.normalize("NFD", ch)
        if ch in LETTERS:
            out.append(LETTERS[ch])
        elif len(d) == 2 and d[1] in ACCENTS and d[0].isascii():
            out.append("{\\" + ACCENTS[d[1]] + (r"\i" if d[0] == "i" else d[0]) + "}")
        else:
            out.append(ch)
    return "".join(out).replace("@XBAR@", r"$\bar{X}$")


VENUES = {"CVPR 2026": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)", "Transactions on machine learning research": "Transactions on Machine Learning Research",
          "ICLR2024": "International Conference on Learning Representations", "ICLR 2024": "International Conference on Learning Representations"}


def _crossref_bibtex(key: str, w: dict, c: dict) -> str:
    """Entry with venue, volume, issue and pages of the Crossref record. The title of the verified work is kept."""
    f = {"title": "{" + _tex_escape(w["title"]) + "}", "author": " and ".join(_tex_escape(f"{a['family']}, {a['given']}".strip(", ")) for a in c["authors"]),
         "year": str(w.get("year_override") or c["year"] or w["year"])}
    venue = w.get("venue_override") or (c["container"][-1] if c["container"] else w.get("venue") or "")
    venue = venue.replace("Procedings", "Proceedings")
    if c["type"] == "journal-article":
        etype, f["journal"] = "article", _tex_escape(venue)
    else:
        etype, f["booktitle"] = "inproceedings", _tex_escape(venue)
        if len(c["container"]) > 1:
            f["series"] = _tex_escape(c["container"][0])
    for name, val in (("volume", c["volume"]), ("number", c["issue"]), ("pages", c["page"] or c["article_number"])):
        if val and not (name == "pages" and "." in str(val)):  # "87.1-87.12" (BMVC): the journal style garbles dotted pages
            f[name] = re.sub(r"(?<=\d)-(?=\d)", "--", str(val))
    f["doi"] = c["doi"]
    return f"@{etype}{{{key},\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items()) + "\n}\n"


def to_bibtex(key: str, w: dict, crossref: dict | None = None) -> str:
    c = (crossref or {}).get((w.get("doi") or "").lower())
    if c and c["authors"]:
        return _crossref_bibtex(key, w, c)
    venue = w.get("venue_override") or w.get("venue") or ""
    venue = VENUES.get(venue, venue)
    year = w.get("year_override") or w["year"]
    authors = " and ".join(_tex_escape(a) for a in w["authors"])
    fields = {"title": "{" + _tex_escape(w["title"]) + "}", "author": authors, "year": str(year)}
    if venue and CONF_PAT.search(venue):
        etype, fields["booktitle"] = "inproceedings", _tex_escape(venue)
    elif venue and venue.lower() not in ("arxiv", "arxiv.org"):
        etype, fields["journal"] = "article", _tex_escape(venue)
    else:
        etype, fields["journal"] = "article", f"arXiv preprint arXiv:{w['arxiv_id']}" if w.get("arxiv_id") else "Preprint"
    for name, val in (w.get("biblio") or {}).items():
        if val:
            fields["pages" if name == "page" else "number" if name == "issue" else name] = val.replace("-", "--")
    if w.get("series"):
        fields["series"] = w["series"]
    if w.get("doi") and not is_arxiv_doi(w["doi"]):
        fields["doi"] = w["doi"]
    if w.get("arxiv_id"):
        fields.setdefault("doi", f"10.48550/arXiv.{w['arxiv_id']}")
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items())
    return f"@{etype}{{{key},\n{body}\n}}\n"


def export_bib(cited: set[str], registry: dict[str, dict], out: Path) -> tuple[list[str], list[str]]:
    missing = sorted(k for k in cited if k not in registry)
    crossref = read_json(CROSSREF, default={}) or {}
    entries = [to_bibtex(k, registry[k], crossref) for k in sorted(cited) if k in registry]
    header = "% Auto-generated by scripts/check_citations.py from API-verified records only. Do not edit by hand.\n\n"
    atomic_write_text(out, header + "\n".join(entries))
    return missing, sorted(cited & set(registry))
