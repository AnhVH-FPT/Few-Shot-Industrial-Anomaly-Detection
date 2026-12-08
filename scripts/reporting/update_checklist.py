"""Command-line access to RESEARCH_CHECKLIST.docx.

    python scripts/reporting/update_checklist.py task 2.2 --status "[IN PROGRESS]" --evidence "..."
    python scripts/reporting/update_checklist.py review 2 --file research/reports/phase2_.../src/P2_review.md --outcome "AS EXPECTED"
    python scripts/reporting/update_checklist.py approve 2 --note "PI approved in chat on <date>"   # only on the PI's explicit instruction
    python scripts/reporting/update_checklist.py render
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from fsiad.reporting.checklist import OUTCOMES, PROPOSAL_STATUSES, TASK_STATUSES, approve_phase, render_checklist, set_proposal, set_review, set_task
from fsiad.utils.logging_utils import get_logger


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("task")
    t.add_argument("task_id")
    t.add_argument("--status", required=True, choices=TASK_STATUSES)
    t.add_argument("--evidence", default="")
    t.add_argument("--verification", default="")
    t.add_argument("--files", nargs="*")
    r = sub.add_parser("review")
    r.add_argument("phase", type=int)
    r.add_argument("--file", required=True)
    r.add_argument("--outcome", required=True, choices=OUTCOMES)
    a = sub.add_parser("approve")
    a.add_argument("phase", type=int)
    a.add_argument("--note", required=True)
    q = sub.add_parser("proposal", help="ACCEPTED/DECLINED BY PI only after the PI decides in chat")
    q.add_argument("proposal_id")
    q.add_argument("--status", required=True, choices=PROPOSAL_STATUSES)
    q.add_argument("--note", default="")
    sub.add_parser("render")
    args = ap.parse_args()
    log = get_logger("update_checklist")
    if args.cmd == "task":
        set_task(args.task_id, args.status, args.evidence, args.files, args.verification)
    elif args.cmd == "review":
        set_review(args.phase, args.file, args.outcome)
    elif args.cmd == "approve":
        approve_phase(args.phase, args.note)
    elif args.cmd == "proposal":
        set_proposal(args.proposal_id, args.status, args.note)
    else:
        render_checklist()
    log.info(f"checklist updated: {' '.join(sys.argv[1:])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
