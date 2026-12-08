"""Run the full pytest suite, store a JSON summary, log to master.log and refresh the checklist evidence.

Test results are attached as *verification* to the tasks they cover; task status is only set to
[DONE] for tasks whose phase is open (the PI-approval gate is enforced by fsiad.reporting.checklist).
"""
from __future__ import annotations

import re
import subprocess
import sys
import time

import _bootstrap  # noqa: F401

from fsiad.reporting.checklist import load_state, record_task, render_checklist
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import PROJECT_ROOT, RESULTS

# test folder -> tasks whose verification it provides
COVERAGE = {
    "tests/infrastructure": ["0.1"],
    "tests/data": ["0.2", "0.3", "0.4"],
    "tests/literature": ["1.3", "1.6"],
    "tests/governance": ["1.7"],
    "tests/metrics": ["2.1"],
}


def main() -> int:
    log = get_logger("run_tests")
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-rA"], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = proc.stdout + proc.stderr
    summary = re.findall(r"(\d+ (?:passed|failed)[^\n]*?) in [\d.]+s", out)
    passed = [l.split(" ", 1)[1] for l in out.splitlines() if l.startswith("PASSED ")]
    failed = [l.split(" ", 1)[1] for l in out.splitlines() if l.startswith(("FAILED ", "ERROR "))]
    res = {"exit_code": proc.returncode, "summary": summary[-1] if summary else "", "passed": passed, "failed": failed,
           "seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(RESULTS / "test_report.json", res)
    log.info(f"pytest: {res['summary']} (exit {proc.returncode})")
    for f in failed:
        log.error(f"FAILED {f}")

    state = load_state()
    stamp = res["utc"][:10]
    for folder, tasks in COVERAGE.items():
        n_pass = sum(p.startswith(folder) for p in passed)
        n_fail = sum(f.startswith(folder) for f in failed)
        if n_pass + n_fail == 0:
            continue
        verdict = "[PASSED]" if n_fail == 0 else "[FAILED]"
        for t in tasks:
            cur = dict(state["tasks"].get(t) or state.get("deferred", {}).get(t) or {})
            status = cur.get("status", "[PENDING]")
            if t == "2.1" and status == "[PENDING]" and n_fail == 0:
                status = "[DONE]"  # the metric suite is complete when its tests pass
                cur["evidence"] = ("src/fsiad/metrics/: native-resolution histogram P-AUROC/AUPRO@0.3, image metrics, P3 size "
                                   "bins and defect-type AUROC, P4 normalization / split-conformal / conformal-risk-control, "
                                   "Wilcoxon (pratt) + Holm + bootstrap CI + rank-biserial, CUDA-event latency / peak-VRAM "
                                   "profiler, atomic metrics.json writer.")
                cur["files"] = ["src/fsiad/metrics/", "tests/metrics/test_metrics.py"]
            if n_fail:
                status = "[FAILED]"
            record_task(t, status, cur.get("evidence", ""), cur.get("files"),
                        f"{verdict} {folder}: {n_pass} passed, {n_fail} failed ({stamp}).", render=False, log=log)
    render_checklist()
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
