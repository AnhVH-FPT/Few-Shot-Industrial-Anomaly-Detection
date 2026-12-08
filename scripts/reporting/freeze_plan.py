"""Freeze (or amend) the research plan and pre-registration.

Renders research/reports/phase1_literature_and_design/03_research_plan_and_preregistration.docx from its Markdown source and records
SHA-256 fingerprints of the source, the resolved Markdown and the .docx in
logs/system/frozen_plans.json. A frozen plan can only be changed with --amend "<reason>", which
appends a new version and keeps the history. scripts/reporting/build_reports.py refuses to rebuild a frozen
document whose source no longer matches its fingerprint.

Usage:
    python scripts/reporting/freeze_plan.py                      # first freeze (fails if already frozen)
    python scripts/reporting/freeze_plan.py --amend "reason"     # amendment
    python scripts/reporting/freeze_plan.py --verify             # check fingerprints, exit 1 on mismatch
"""
from __future__ import annotations

import argparse
import sys
import time

import _bootstrap  # noqa: F401
from build_reports import FROZEN, SPECS, build_one, harvest_stats_md, sota_tables_md

from fsiad.data.splits import file_sha256
from fsiad.literature.bibtex import load_registry, make_cite_formatter
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import PROJECT_ROOT, phase_src

NAME = "03_research_plan_and_preregistration"


def verify(state: dict, log) -> bool:
    ok = True
    for name, rec in state.get("plans", {}).items():
        v = rec["versions"][-1]
        for key, path in (("source_sha256", v["source"]), ("docx_sha256", v["docx"])):
            cur = file_sha256(PROJECT_ROOT / path)
            if cur != v[key]:
                log.error(f"{name} v{v['version']}: {path} fingerprint mismatch")
                ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amend", metavar="REASON", help="record an amendment with this justification")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    log = get_logger("freeze_plan")
    state = read_json(FROZEN, default={"plans": {}}) or {"plans": {}}
    if args.verify:
        ok = verify(state, log)
        log.info(f"frozen-plan verification: {'PASSED' if ok else 'FAILED'}")
        return 0 if ok else 1

    rec = state["plans"].get(NAME)
    if rec and not args.amend:
        log.error(f"{NAME} is already frozen (v{rec['versions'][-1]['version']}); use --amend \"<reason>\"")
        return 1
    phase, title, subtitle = next((ph, t, s) for ph, n, t, s in SPECS if n == NAME)
    registry = load_registry()
    docx, resolved = build_one(phase, NAME, title, subtitle, registry, make_cite_formatter(registry),
                               {"{{HARVEST_STATS}}": harvest_stats_md(), "{{SOTA_TABLES}}": sota_tables_md()}, log)
    src = phase_src(phase) / f"{NAME}.md"
    version = 1 if not rec else rec["versions"][-1]["version"] + 1
    entry = {
        "version": version,
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": src.relative_to(PROJECT_ROOT).as_posix(), "source_sha256": file_sha256(src),
        "resolved": resolved.relative_to(PROJECT_ROOT).as_posix(), "resolved_sha256": file_sha256(resolved),
        "docx": docx.relative_to(PROJECT_ROOT).as_posix(), "docx_sha256": file_sha256(docx),
        "amendment_reason": args.amend,
    }
    state["plans"].setdefault(NAME, {"versions": []})["versions"].append(entry)
    atomic_write_json(FROZEN, state)
    log.info(f"frozen {NAME} v{version}: docx sha256={entry['docx_sha256']}")

    from fsiad.reporting.checklist import record_task

    record_task("1.7", "[DONE]", f"PI chose P2 + P1 (core) with P3/P4 analyses and a pre-declared pivot; plan frozen as v{version} "
             f"(docx SHA-256 {entry['docx_sha256'][:12]}...)" + (f"; amendment: {args.amend}" if args.amend else "") + ".",
             [entry["docx"], "logs/system/frozen_plans.json"], verification="tests/governance/test_frozen_plan.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
