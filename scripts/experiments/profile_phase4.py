"""Phase 4 / Steps 4.3 (matched-latency budget B*) and 4.5 (H4' edge-GPU profiling), plan v5 Sections 11.4-11.5.

No test image is read: queries are the val_normal images of the profiling units, supports are the fixed splits.

Protocol (plan Section 4.1, H4): batch 1, fp16, 10 warm-up images, mean over 50 timed images (val_normal images
cycled), CUDA events, disk I/O excluded, end-to-end per-image inference from the RGB array to the anomaly map and the
image score; peak allocated VRAM = max over fitting and inference (torch.cuda.max_memory_allocated).

Profiling units (declared before measurement; the same units as the Phase 2 clean profile, P2-8):
(mvtec_ad, screw), (mvtec_ad, carpet), (visa, pcb1), (mpdd, tubes) x K in {1, 8}, seed 42.

Systems: the primary system (AnomalyDINO ViT-B/14 agnostic, 448 px), AnomalyDINO ViT-S/14 agnostic, the foveated
system at every B in {0, 2, 4, 8, 16}, and a single 672-px pass of the primary system.

B* (plan Section 11.4, step 7): the largest B in {2, 4, 8, 16} whose mean latency over the eight profiling units does
not exceed the mean latency of the 672-px single pass over the same units; if none qualifies, B* = 2 and the H2'
comparison is flagged as latency-unmatched.

Run with nothing else on the GPU. Output: outputs/results/phase4/profile_phase4.json (atomic, resumable per unit).
Usage:  python scripts/experiments/profile_phase4.py --auto-resume
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch

from fsiad.baselines.anomalydino import AnomalyDINO
from fsiad.data.datasets import ValNormalSet
from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import load_rgb
from fsiad.metrics.profiler import profile_callable
from fsiad.models.foveated import BUDGETS, FoveatedPrimary
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything
from profile_baselines import gpu_is_exclusive

OUT = RESULTS / "phase4" / "profile_phase4.json"
UNITS = [("mvtec_ad", "screw"), ("mvtec_ad", "carpet"), ("visa", "pcb1"), ("mpdd", "tubes")]
SHOTS = (1, 8)
SEED = 42
WARMUP, REPEATS = 10, 50
SYSTEMS = ("primary_vitb14_448", "anomalydino_vits14_agnostic", *[f"foveated_B{b}" for b in BUDGETS], "single_672")


def peak_reset():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_gb() -> float:
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


def measure(system: str, ds: str, cat: str, supports, queries, shared: dict) -> dict:
    peak_reset()
    t0 = time.perf_counter()
    if system in ("primary_vitb14_448", "single_672", "anomalydino_vits14_agnostic"):
        variant = "vits14" if system.startswith("anomalydino_vits") else "vitb14"
        res = 672 if system == "single_672" else 448
        ext = shared.get(variant)
        m = AnomalyDINO(variant, "agnostic", res, ds, half=True, extractor=ext)
        shared[variant] = m.ext
        m.fit(supports, cat, SEED)
        fit_s, fit_peak = time.perf_counter() - t0, peak_gb()
        fn = lambda im: m.score(m.prepare_test([im], cat))  # noqa: E731
    else:
        B = int(system.split("_B")[1])
        f = FoveatedPrimary(ds, half=True, with_672=False) if "fov" not in shared else shared["fov"]
        shared["fov"] = f
        f.set_dataset(ds)
        f.fit(supports, cat)
        fit_s, fit_peak = time.perf_counter() - t0, peak_gb()
        fn = lambda im: f.infer(im, cat, B)  # noqa: E731
    prof = profile_callable(fn, queries, warmup=WARMUP, repeats=REPEATS)
    prof["fit_seconds"] = fit_s
    prof["peak_vram_fit_gb"] = fit_peak
    prof["peak_vram_gb"] = max(fit_peak, (prof["peak_vram_allocated_mb"] or 0) / 1024)
    return prof


def summarize(res: dict) -> dict:
    lat = {s: float(np.mean([u["systems"][s]["latency_ms"]["mean"] for u in res["units"].values()])) for s in SYSTEMS}
    ok = [b for b in (2, 4, 8, 16) if lat[f"foveated_B{b}"] <= lat["single_672"]]
    b_star = max(ok) if ok else 2
    return {"mean_latency_ms_over_units": lat, "B_star": b_star, "latency_matched": bool(ok),
            "rule": "largest B in {2,4,8,16} with mean latency <= single 672-px pass (plan v5 11.4 step 7)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("profile_phase4")
    res = read_json(OUT) if (args.auto_resume and OUT.exists()) else {"units": {}}
    shared: dict = {}
    for ds, cat in UNITS:
        for k in SHOTS:
            key = f"{ds}|{cat}|{k}"
            if key in res["units"]:
                continue
            seed_everything(SEED)
            excl, smi = gpu_is_exclusive()
            supports = [load_rgb(p) for p in load_split(ds, k, SEED)["categories"][cat]["support"]]
            queries = [load_rgb(p) for p in ValNormalSet(ds, cat, SEED).images]
            unit = {"dataset": ds, "category": cat, "k": k, "seed": SEED, "gpu_exclusive": excl, "gpu_check": smi,
                    "image_size": list(queries[0].shape[:2]), "systems": {}}
            for s in SYSTEMS:
                unit["systems"][s] = measure(s, ds, cat, supports, queries, shared)
                p = unit["systems"][s]
                log.info(f"{key} {s}: mean {p['latency_ms']['mean']:.1f} ms, peak {p['peak_vram_gb']:.2f} GB")
            res["units"][key] = unit
            res["environment"] = environment_fingerprint()
            res["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            atomic_write_json(OUT, res)
    res["summary"] = summarize(res)
    res["protocol"] = {"warmup": WARMUP, "repeats": REPEATS, "batch": 1, "fp16": True, "queries": "val_normal",
                       "units": [f"{d}|{c}" for d, c in UNITS], "shots": list(SHOTS), "seed": SEED}
    atomic_write_json(OUT, res)
    log.info(f"B* = {res['summary']['B_star']} (matched={res['summary']['latency_matched']}); "
             f"{res['summary']['mean_latency_ms_over_units']}")
    record_task("4.3", "[IN PROGRESS]", evidence=f"Matched-latency budget B* = {res['summary']['B_star']} measured on "
                "val_normal (profile_phase4.json) before any foveated test evaluation.",
                files=["outputs/results/phase4/profile_phase4.json", "src/fsiad/models/foveated.py",
                       "tests/models/test_foveated.py"], log=log)


if __name__ == "__main__":
    main()
