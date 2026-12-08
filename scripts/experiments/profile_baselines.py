"""Phase 2 (accepted proposal P2-8): clean latency and memory profile of every baseline under exclusive GPU use.

Phase 2 baseline runs shared the GPU between up to seven processes, so their timings are indicative only. This
script re-measures each method in a single process with nothing else on the GPU:

* query images are ``val_normal`` images (never test images: no locked data is read, CLAUDE.md §3.1);
* the method is fitted on the K supports of seed 42 (K in {1, 8}); end-to-end per-image latency is the time of
  ``score(prepare_test([image]))`` measured with CUDA events after warm-up (fsiad.metrics.profiler);
* peak allocated VRAM covers fit and scoring; fit time is reported separately.

Run only when no other GPU job is active. Results: outputs/results/latency_clean.json (atomic, resumable).

Usage:  python scripts/experiments/profile_baselines.py --auto-resume [--methods ...]
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch

from fsiad.data.datasets import ValNormalSet
from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import load_rgb
from fsiad.metrics.profiler import profile_callable
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything
from run_baselines import METHODS, SENSITIVITY_METHODS, build

OUT = RESULTS / "latency_clean.json"
UNITS = [("mvtec_ad", "screw"), ("mvtec_ad", "carpet"), ("visa", "pcb1"), ("mpdd", "tubes")]
SHOTS = (1, 8)
SEED = 42


def gpu_is_exclusive() -> tuple[bool, str]:
    import subprocess

    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True)
    # On Windows (WDDM) nvidia-smi lists every desktop process with used_memory "[N/A]"; those are not compute jobs.
    # A competing job is another process with a measurable allocation, or another Python process on the machine.
    import os
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    others = [l for l in lines if "N/A" not in l and l.split(",")[0].strip() != str(os.getpid())]
    ps = subprocess.run(["powershell", "-NoProfile", "-Command",
                         "(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\").ProcessId"],
                        capture_output=True, text=True) if os.name == "nt" else None
    py = [p for p in (ps.stdout.split() if ps else []) if p.strip() and p.strip() not in (str(os.getpid()), str(os.getppid()))]
    return not others and not py, f"compute={others}; other_python={py}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=32)
    args = ap.parse_args()
    log = get_logger("profile_baselines")
    res = read_json(OUT) if (args.auto_resume and OUT.exists()) else {"units": {}}
    for name in args.methods:
        if name not in METHODS + SENSITIVITY_METHODS:
            raise SystemExit(f"unknown method {name}")
        method = None
        for ds, cat in UNITS:
            for k in SHOTS:
                key = f"{name}|{ds}|{cat}|{k}"
                if key in res["units"]:
                    continue
                if method is None:
                    method = build(name, True)
                if hasattr(method, "dataset"):
                    method.dataset = ds
                excl, smi = gpu_is_exclusive()
                seed_everything(SEED)
                supports = [load_rgb(p) for p in load_split(ds, k, SEED)["categories"][cat]["support"]]
                queries = [load_rgb(p) for p in ValNormalSet(ds, cat, SEED).images]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                method.fit(supports, cat, SEED)
                torch.cuda.synchronize()
                fit_s = time.perf_counter() - t0
                prof = profile_callable(lambda im: method.score(method.prepare_test([im], cat)), queries,
                                        warmup=args.warmup, repeats=args.repeats)
                res["units"][key] = {"method": name, "dataset": ds, "category": cat, "k": k, "seed": SEED,
                                     "fit_seconds": fit_s, **prof, "gpu_exclusive": excl,
                                     "image_size": list(queries[0].shape[:2])}
                log.info(f"{key}: p50 {prof['latency_ms']['p50']:.1f} ms/image, "
                         f"peak {(prof['peak_vram_allocated_mb'] or 0) / 1024:.2f} GB, fit {fit_s:.1f} s, exclusive={excl}")
                res["environment"] = environment_fingerprint()
                res["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                atomic_write_json(OUT, res)
        del method
        torch.cuda.empty_cache()
    n = len(res["units"])
    log.info(f"clean latency profile: {n} units in {OUT}")


if __name__ == "__main__":
    main()
