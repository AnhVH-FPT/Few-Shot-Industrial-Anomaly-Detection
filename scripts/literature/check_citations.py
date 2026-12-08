"""Citation gate: export research/paper/references.bib with exactly the cited keys and verify 1:1 consistency.

Scans research/reports/**/*.md and research/paper/**/*.tex for [@key] / \\cite{key}. Fails (exit 1) on any
unregistered key, any key whose record is not in the API-verified pool, or any orphan bib entry.
"""
from __future__ import annotations

import re
import sys

import _bootstrap  # noqa: F401

from fsiad.literature.bibtex import cited_keys, export_bib, load_registry
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import PAPER, PROJECT_ROOT, REPORTS, RESULTS

BIB = PAPER / "references.bib"


def main() -> int:
    log = get_logger("check_citations")
    sources = sorted(REPORTS.rglob("*.md")) + sorted(PAPER.rglob("*.tex"))
    cited = cited_keys(sources)
    try:
        registry = load_registry()
    except KeyError as e:
        log.error(str(e))
        return 1
    missing, written = export_bib(cited, registry, BIB)
    bib_keys = set(re.findall(r"^@\w+\{([^,]+),", BIB.read_text(encoding="utf-8"), re.M))
    orphans = sorted(bib_keys - cited)
    report = {"sources_scanned": [p.relative_to(PROJECT_ROOT).as_posix() for p in sources], "n_cited": len(cited),
              "n_bib_entries": len(bib_keys), "missing": missing, "orphans": orphans,
              "status": "PASSED" if not missing and not orphans and bib_keys == cited else "FAILED"}
    atomic_write_json(RESULTS / "citation_check.json", report)
    log.info(f"citation check: cited={len(cited)} bib={len(bib_keys)} missing={missing} orphans={orphans} -> {report['status']}")
    if report["status"] == "PASSED":
        from fsiad.reporting.checklist import record_task

        record_task("1.6", "[DONE]", f"{len(cited)} cited keys = {len(bib_keys)} BibTeX entries; 0 missing, 0 orphans.",
                 ["research/paper/references.bib", "outputs/results/citation_check.json"])
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
