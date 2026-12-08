"""Task 5.10 (accepted proposals P4-4 and P4-5): background masking on the GPU, its agreement with the CPU version, and a
repeated latency profile. This is a new analysis next to the failed H4' verdict; it does not change that verdict.

    python scripts/experiments/gpu_masking.py --stage agreement --auto-resume
    python scripts/experiments/gpu_masking.py --stage profile --auto-resume      # run with nothing else on the GPU

Agreement: support (K = 8) and val_normal images of seed 42 of the masked MVTec AD and VisA categories. For each image the
two masks and the two image scores (K = 8 memory) are compared. No test image is read.

Profile: RUNS complete passes over the eight Phase 4 profiling units and all systems, with the Phase 4 protocol (batch 1,
fp16, 10 warm-up and 50 timed images). The order of the systems is rotated between passes. The spread between passes is
the standard deviation of the pass means. Queries are val_normal images; for MPDD they are the support images, because plan
v5 (11.3) restricts its val_normal pool.

Output: outputs/results/phase4_followup/gpu_masking/{agreement.json, profile.json}
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from fsiad.baselines.anomalydino import MASKING, AnomalyDINO, background_mask, background_mask_gpu
from fsiad.baselines.base import mean_top1p, nn_min_cosine_distance
from fsiad.data.datasets import ValNormalSet
from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import load_rgb
from fsiad.metrics.profiler import profile_callable
from fsiad.models.foveated import FoveatedPrimary
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything
from profile_baselines import gpu_is_exclusive
from profile_phase4 import REPEATS, SEED, SHOTS, UNITS, WARMUP, peak_gb, peak_reset

OUT = RESULTS / "phase4_followup" / "gpu_masking"
RUNS = 5
BASES = ("primary_vitb14_448", "anomalydino_vits14_agnostic", "foveated_B8", "single_672")
SYSTEMS = [f"{b}|{m}" for b in BASES for m in ("cpu", "gpu")]
LIMIT_MS, LIMIT_GB = 250.0, 4.0                       # the H4' bounds


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def agreement(resume: bool, log) -> None:
    path = OUT / "agreement.json"
    res = (read_json(path) if resume else None) or {"units": {}}
    for variant in ("vitb14", "vits14"):
        m = None
        for ds in ("mvtec_ad", "visa"):
            for cat in (c for c, on in MASKING[ds].items() if on):
                key = f"{variant}|{ds}|{cat}"
                if key in res["units"]:
                    continue
                seed_everything(SEED)
                m = m or AnomalyDINO(variant, "agnostic", 448, ds)
                m.dataset = ds
                sup = [load_rgb(p) for p in load_split(ds, 8, SEED)["categories"][cat]["support"]]
                m.fit(sup, cat, SEED)
                rows = []
                for img in sup + [load_rgb(p) for p in ValNormalSet(ds, cat, SEED).images]:
                    t, grid = m._tokens(img)
                    a, b = background_mask(t.cpu().numpy(), grid), background_mask_gpu(t, grid)
                    d = nn_min_cosine_distance(F.normalize(t, dim=-1).to(torch.float16), m.memory).cpu().numpy()
                    rows.append((float((a != b).mean()), abs(mean_top1p(d * a) - mean_top1p(d * b)), float(a.mean())))
                r = np.array(rows)
                res["units"][key] = {"n_images": len(r), "n_identical_masks": int((r[:, 0] == 0).sum()),
                                     "max_share_of_differing_patches": float(r[:, 0].max()), "max_abs_image_score_diff": float(r[:, 1].max()),
                                     "mean_foreground_share": float(r[:, 2].mean())}
                atomic_write_json(path, res)
                log.info(f"agreement {key}: {res['units'][key]}")
    u = res["units"].values()
    res["summary"] = {"n_units": len(res["units"]), "n_images": sum(x["n_images"] for x in u),
                      "n_identical_masks": sum(x["n_identical_masks"] for x in u),
                      "max_share_of_differing_patches": max(x["max_share_of_differing_patches"] for x in u),
                      "max_abs_image_score_diff": max(x["max_abs_image_score_diff"] for x in u)}
    res.update(environment=environment_fingerprint(), created_utc=stamp())
    atomic_write_json(path, res)
    log.info(f"agreement summary: {res['summary']}")


def measure(system: str, ds: str, cat: str, supports, queries, shared: dict) -> dict:
    base, where = system.split("|")
    peak_reset()
    if base == "foveated_B8":
        f = shared["fov"]
        f.set_dataset(ds)
        f.coarse.gpu_mask = where == "gpu"
        f.fit(supports, cat)
        fit_peak, fn = peak_gb(), (lambda im: f.infer(im, cat, 8))
    else:
        variant = "vits14" if "vits14" in base else "vitb14"
        m = AnomalyDINO(variant, "agnostic", 672 if base == "single_672" else 448, ds, extractor=shared.get(variant), gpu_mask=where == "gpu")
        shared[variant] = m.ext
        m.fit(supports, cat, SEED)
        fit_peak, fn = peak_gb(), (lambda im: m.score(m.prepare_test([im], cat)))
    p = profile_callable(fn, queries, warmup=WARMUP, repeats=REPEATS)
    if base == "foveated_B8":
        f.fine_memory = f.coarse.memory = None            # do not let this memory count for the next system
    return {"latency_ms": p["latency_ms"], "peak_vram_gb": max(fit_peak, (p["peak_vram_allocated_mb"] or 0) / 1024)}


def profile(resume: bool, log) -> None:
    path = OUT / "profile.json"
    res = (read_json(path) if resume else None) or {"passes": {}}
    fov = FoveatedPrimary("mvtec_ad", with_672=False)
    shared = {"fov": fov, "vitb14": fov.ext}              # one ViT-B/14 for all systems
    for run in range(RUNS):
        order = SYSTEMS[run * 2 % len(SYSTEMS):] + SYSTEMS[:run * 2 % len(SYSTEMS)]
        for ds, cat in UNITS:
            for k in SHOTS:
                key = f"run{run}|{ds}|{cat}|k{k}"
                if key in res["passes"]:
                    continue
                seed_everything(SEED)
                excl, smi = gpu_is_exclusive()
                sup = [load_rgb(p) for p in load_split(ds, k, SEED)["categories"][cat]["support"]]
                q = load_split(ds, 8, SEED)["categories"][cat]["support"] if ds == "mpdd" else ValNormalSet(ds, cat, SEED).images
                queries = [load_rgb(p) for p in q]
                sys_res = {s: measure(s, ds, cat, sup, queries, shared) for s in order}
                excl2, smi2 = gpu_is_exclusive()
                res["passes"][key] = {"gpu_exclusive": excl and excl2, "gpu_check": [smi, smi2], "started_order": order, "systems": sys_res,
                                      "created_utc": stamp()}
                res["environment"] = environment_fingerprint()
                atomic_write_json(path, res)
                log.info(f"{key}: " + ", ".join(f"{s} {v['latency_ms']['mean']:.0f}" for s, v in sys_res.items()) + f" ms; exclusive {excl and excl2}")
    out = {}
    for s in SYSTEMS:
        units = {}
        for ds, cat in UNITS:
            for k in SHOTS:
                r = [res["passes"][f"run{i}|{ds}|{cat}|k{k}"]["systems"][s] for i in range(RUNS)]
                lat = np.array([x["latency_ms"]["mean"] for x in r])
                units[f"{ds}|{cat}|k{k}"] = {"latency_ms_mean": float(lat.mean()), "latency_ms_std_between_runs": float(lat.std(ddof=1)),
                                             "latency_ms_min_run": float(lat.min()), "latency_ms_max_run": float(lat.max()),
                                             "peak_vram_gb": float(max(x["peak_vram_gb"] for x in r))}
        worst = max(u["latency_ms_max_run"] for u in units.values())
        vram8 = max(u["peak_vram_gb"] for n, u in units.items() if n.endswith("k8"))
        out[s] = {"units": units, "max_latency_ms_over_units_and_runs": worst, "peak_vram_gb_k8": vram8,
                  "n_unit_runs_within_250_ms": int(sum(res["passes"][f"run{i}|{d}|{c}|k{k}"]["systems"][s]["latency_ms"]["mean"] <= LIMIT_MS
                                                       for i in range(RUNS) for d, c in UNITS for k in SHOTS)),
                  "n_unit_runs": RUNS * len(UNITS) * len(SHOTS), "meets_h4_bounds_in_every_run": bool(worst <= LIMIT_MS and vram8 < LIMIT_GB)}
        log.info(f"{s}: worst {worst:.0f} ms, VRAM K=8 {vram8:.2f} GB, within bounds in every run: {out[s]['meets_h4_bounds_in_every_run']}")
    res["summary"] = out
    res["all_passes_exclusive"] = all(p["gpu_exclusive"] for p in res["passes"].values())
    res["status"] = "new analysis after the H4' verdict (accepted proposals P4-4, P4-5); H4' stays not supported"
    res["protocol"] = {"runs": RUNS, "warmup": WARMUP, "repeats": REPEATS, "batch": 1, "fp16": True, "seed": SEED}
    atomic_write_json(path, res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("agreement", "profile"), required=True)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("gpu_masking", run_log=LOGS / "runs" / "gpu_masking.log")
    (agreement if args.stage == "agreement" else profile)(args.auto_resume, log)


if __name__ == "__main__":
    main()
