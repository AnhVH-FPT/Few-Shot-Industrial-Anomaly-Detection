"""Build research/literature/curated/citation_registry.json from a curated list of verified identifiers.

Keys for seed papers are fixed in configs/literature.yaml; all other keys are generated
as <first-author-lastname><year><first-significant-title-word>. A work that is not in the
API-verified pool cannot be registered (load_pool raises), which prevents fabricated citations.
"""
from __future__ import annotations

import re
import unicodedata

import _bootstrap  # noqa: F401

from fsiad.literature.bibtex import REGISTRY, load_pool
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_LITERATURE

STOP = {"a", "an", "the", "on", "of", "for", "via", "with", "and", "to", "in", "is", "are", "when", "how", "one", "many",
        "toward", "towards", "search", "all", "you", "need"}

# Works selected for the related-work report (identifiers only; metadata comes from the APIs).
EXTRA_IDS = {
    # short handle used in report sources -> identifier in the verified pool
    "subspacead": "arxiv:2602.23013",
    "localsubspacead": "arxiv:2611.32424",
    "dplmad": "arxiv:2611.35541",
    "visionad": "arxiv:2504.11895",
    "superad": "arxiv:2505.19750",
    "advrobust": "arxiv:2510.13643",
    "contaminationaware": "arxiv:2608.22082",
    "certlimits": "arxiv:2610.00236",
    "flownomaly": "arxiv:2610.32964",
    "foundad": "arxiv:2510.01934",
    "fastref": "arxiv:2506.21398",
    "foads": "arxiv:2403.18201",
    "foct": "doi:10.1145/3664647.3680771",
    "scaledino": "doi:10.1109/aiahpc71467.2026.11795072",
    "hirad": "doi:10.1109/tcsvt.2026.3751506",
    "rcfsiad": "doi:10.28979/jarnas.1957308",
    "mvtecad2study": "doi:10.1109/access.2026.3733273",
    "tsmr": "doi:10.3390/s26113537",
    "cff": "doi:10.3390/s26072164",
    "mvtecad2": "arxiv:2503.21622",
    "realiad": "arxiv:2403.12580",
    "duoad": "arxiv:2607.23924",
    # Added for the expanded related-work report (2026-11-30, second pass)
    "inpformer": "arxiv:2503.02424",
    "aaclip": "arxiv:2503.06661",
    "logsad": "arxiv:2503.18325",
    "anogen": "arxiv:2505.09263",
    "hypergraphnwm": "arxiv:2606.25368",
    "verdictad": "arxiv:2611.02654",
    "plscea": "arxiv:2609.03655",
    "mrad": "arxiv:2602.00522",
    "keepad": "arxiv:2608.03681",
    "codegraph": "arxiv:2510.10456",
    "samlad": "arxiv:2406.00625",
    "anomalygpt": "doi:10.1609/aaai.v38i3.27963",
    "metauas": "arxiv:2505.09265",
    "phreg": "arxiv:2505.21501",
    "imiad": "doi:10.1109/tcyb.2024.3357213",
    "regadtnnls": "doi:10.1109/tnnls.2024.3465446",
}


# Venue corrections backed by evidence in the downloaded full text (page header), recorded with the source.
VENUE_OVERRIDES = {
    "visionad": {"venue_override": "ACM International Conference on Multimedia (MM '25)",
                 "evidence": "research/literature/fulltext/2504.11895.pages.json p7 header: 'MM ’25, October 27-31, 2025, Dublin, Ireland'"},
    "codegraph": {"authors_override": ["Tai Le-Gia", "Jaehyun Ahn"],
                  "evidence": "Semantic Scholar record lists 'Jaehyun Ahn'; the arXiv record lists the name family-name-first."},
    "foundad": {"venue_override": "arXiv", "year_override": 2025,
                "evidence": "Only OpenAlex lists an ICLR venue; not confirmed by arXiv/Crossref, so cited as a preprint."},
}


def auto_key(w: dict) -> str:
    first = (w["authors"] or ["anon"])[0]
    surname = first.split(",")[0] if "," in first else first.split()[-1]
    last = unicodedata.normalize("NFKD", surname).encode("ascii", "ignore").decode().lower()
    last = re.sub(r"[^a-z]", "", last) or "anon"
    words = [x for x in re.findall(r"[A-Za-z0-9]+", w["title"]) if x.lower() not in STOP]
    return f"{last}{w['year']}{(words[0] if words else 'work').lower()}"


def main() -> None:
    log = get_logger("build_citation_registry")
    cfg = load_config(CONFIG_LITERATURE / "literature.yaml")
    pool = load_pool()
    reg: dict[str, dict] = {}
    handles: dict[str, str] = {}
    for s in cfg["seed_papers"]:
        ident = f"arxiv:{s['arxiv']}" if s.get("arxiv") else f"doi:{s['doi'].lower()}"
        if ident not in pool:
            raise SystemExit(f"seed {s['key']} ({ident}) not in verified pool")
        reg[s["key"]] = {"id": ident, "short": s["short"]}
        handles[s["key"]] = s["key"]
    for handle, ident in EXTRA_IDS.items():
        w = pool.get(ident)
        if w is None:
            raise SystemExit(f"{handle}: {ident} not in verified pool")
        key = auto_key({**w, "year": VENUE_OVERRIDES.get(handle, {}).get("year_override", w["year"])})
        if key in reg and reg[key]["id"] != ident:
            key += "b"
        reg[key] = {"id": ident, "short": handle, **VENUE_OVERRIDES.get(handle, {})}
        handles[handle] = key
    atomic_write_json(REGISTRY, reg)
    atomic_write_json(REGISTRY.with_name("handle_to_key.json"), handles)
    log.info(f"citation registry: {len(reg)} verified works")
    for h, k in handles.items():
        if h != k:
            print(f"{h:20s} -> {k}")


if __name__ == "__main__":
    main()
