"""Print the live state of the project: phases, open tasks, open proposals, run progress and running jobs. Read-only.

    python scripts/qa/project_status.py

Run this first in every new session. It reads the records, so it is more current than any text in HANDOVER.md.
"""
from __future__ import annotations

import subprocess
import sys

import _bootstrap  # noqa: F401

from fsiad.data.splits import load_split
from fsiad.reporting.checklist import load_definition
from fsiad.utils.atomic_io import read_json
from fsiad.utils.paths import LOGS, RESULTS


def count(folder) -> int:
    return sum(1 for _ in folder.rglob("*.json")) if folder.exists() else 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    st = read_json(LOGS / "system" / "checklist_state.json")
    print("PHASES")
    for p in load_definition()["phases"]:
        rec = st["phases"].get(str(p["id"]), {})
        tasks = [(t["id"], st["tasks"].get(t["id"], {}).get("status", "[PENDING]"), t["title"]) for t in p["tasks"]]
        done = sum(s == "[DONE]" for _, s, _ in tasks)
        ok = "approved by PI" if (rec.get("pi_approval") or {}).get("approved") else "NOT approved"
        print(f"  {p['id']}  {done}/{len(tasks)} tasks done, {ok}, review: {rec.get('outcome', 'none')}")
        for i, s, t in tasks:
            if s != "[DONE]":
                print(f"       {i:5} {s:14} {t[:110]}")
    print("OPEN PROPOSALS (only the PI accepts or declines)")
    for k, v in st["proposals"].items():
        if v["status"] not in ("RESOLVED", "DECLINED", "DECLINED BY PI"):
            print(f"  {k:6} {v['status']:15} {v['Priority']:7} {v['Issue or proposal'][:100]}")
    print("RUNS")
    h6 = read_json(RESULTS / "h6" / "h6_results.json")
    print(f"  H6: {'supported' if h6 and h6['supported'] else 'no verdict' if not h6 else 'not supported'} (final; never run again)")
    n_cat = sum(len(load_split(ds, 2, 42)["categories"]) for ds in ("mvtec_ad", "visa", "mpdd", "mvtec_ad_2"))
    for det in ("anomalydino_vitb14_agnostic", "winclip_plus", "patchcore_wrn50", "subspacead_vitb14"):
        print(f"  threshold study, {det}: {count(RESULTS / 'threshold_study' / 'units' / det)}/{n_cat * 15} units")
    print(f"  threshold study analyzed: {(RESULTS / 'threshold_study' / 'summary.json').exists()}")
    if sys.platform == "win32":
        cmd = "Get-CimInstance Win32_Process | ? { $_.Name -like 'python*' -and $_.CommandLine -notlike '*project_status*' } | % { $_.CommandLine }"
        jobs = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()
        print("PYTHON JOBS RUNNING ON THIS MACHINE\n  " + (jobs.replace("\n", "\n  ") or "none"))


if __name__ == "__main__":
    main()
