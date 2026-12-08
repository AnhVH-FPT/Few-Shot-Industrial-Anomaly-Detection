"""Phase 2 / Step 2.4 (closing): completeness check, aggregation and baseline_availability.json.

Aggregation follows the pre-registered reporting rule: for each (method, dataset, K) the category-averaged metric
is computed per seed, then mean +/- std over the five seeds is reported; per-category means over seeds are kept.

Usage (from repository root):
    python scripts/experiments/finalize_baselines.py
"""
from __future__ import annotations

import json
import subprocess
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import BASELINE_RESULTS, result_path
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_EXPERIMENTS, DATA_ARCHIVES, RESULTS
from fsiad.utils.seeding import environment_fingerprint
from run_baselines import METHODS, SENSITIVITY_METHODS

DATASETS = ("mvtec_ad", "visa", "mpdd")   # MPDD added in Phase 2 (task 2.8, accepted proposal P0-1)
METRICS = ("image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "aupro")


def git_info(name: str) -> dict:
    d = DATA_ARCHIVES / "baseline_code" / name
    if not d.is_dir():
        return {"cloned": False}
    rev = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    date = subprocess.run(["git", "-C", str(d), "log", "-1", "--format=%cI"], capture_output=True, text=True).stdout.strip()
    lic = (d / "LICENSE").read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip() if (d / "LICENSE").exists() else "none"
    return {"cloned": True, "local_copy": f"data/archives/baseline_code/{name}", "commit": rev, "commit_date": date, "license_first_line": lic}


def availability() -> dict:
    return {
        "policy": "Downloaded code is never executed (CLAUDE.md §7). Official code is read and re-implemented in "
                  "src/fsiad/baselines/ on the shared splits, extractor and metric suite; deviations are listed per method.",
        "methods": {
            "PatchCore": {"cite_key": "roth2022patchcore", "official_code": "github.com/amazon-science/patchcore-inspection",
                          **git_info("patchcore-inspection"), "status": "run (re-implementation of official code)",
                          "variants": ["patchcore_wrn50"],
                          "deviations": ["224 x 224 resize without center crop (native-resolution maps)",
                                         "coreset ratio 1.0 (K <= 8 supports)"],
                          "sensitivity_variants": {"patchcore_wrn50_native": "native protocol: 256 resize, 224 center crop, "
                                                   "approximate greedy coreset 10%; out-of-crop border = minimum crop score "
                                                   "(proposal P2-6)"}},
            "AnomalyDINO": {"cite_key": "damm2025anomalydino", "official_code": "github.com/dammsi/AnomalyDINO",
                            **git_info("AnomalyDINO"), "status": "run (re-implementation of official code)",
                            "variants": ["anomalydino_vits14_agnostic", "anomalydino_vits14_no_aug",
                                         "anomalydino_vitb14_agnostic", "anomalydino_vitb14_no_aug"],
                            "deviations": ["fp16 inference", "exact (not randomized) PCA solver for masking",
                                           "exact GPU 1-NN instead of faiss"],
                            "validation": "published-protocol gate (reproducibility_gates.json)",
                            "sensitivity_variants": {"anomalydino_vitl14_agnostic": "ViT-L/14 backbone-scaling row, same protocol"}},
            "SubspaceAD": {"cite_key": "lendering2026subspacead", "official_code": "github.com/CLendering/SubspaceAD",
                           **git_info("SubspaceAD"), "status": "run (re-implementation of official code, equal backbone size)",
                           "variants": ["subspacead_vitb14"],
                           "sensitivity_variants": {"subspacead_vitl14": "ViT-L/14 without registers at 448 px, blocks 13-17 "
                                                    "(authors' ViT-L layer set); the published ViT-G/14 at 672 px exceeds the "
                                                    "reference GPU and was not downloaded (proposal P2-5)"},
                           "deviations": ["DINOv2 ViT-B/14 without registers at 448 px (paper: ViT-G/14 with registers at 672 px); "
                                          "blocks 8-9 as in the authors' backbone ablation for ViT-S/B",
                                          "fp16 feature extraction", "shared sigma_G = 4 pixel-map smoothing"]},
            "DuoAD": {"cite_key": "tang2026duoad", "official_code": "github.com/inventec-ai-center/DuoAD",
                      **git_info("DuoAD"), "status": "run (re-implementation of official release code; PI decision 2026-12-02)",
                      "variants": ["duoad_vitb14"],
                      "deviations": ["DINOv2 ViT-B/14 without registers (release example: dinov2-with-registers-base)",
                                     "auto augmentation analysis on the K supports instead of 30 test images "
                                     "(transductive) or 30 training normals ((K+30)-shot); K = 1 selects no augmentation",
                                     "fp16 inference", "shared bilinear upsampling + sigma_G = 4 pixel-map smoothing"]},
            "WinCLIP+": {"cite_key": "jeong2023winclip", "official_code": None, "status": "run (re-implementation from the paper)",
                         "variants": ["winclip_plus"],
                         "deviations": ["fixed prompt lists; window encoding by token selection; simplified score fusion"]},
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def aggregate(cfg, log) -> tuple[dict, list[str]]:
    summary, missing = {}, []
    for m in METHODS + SENSITIVITY_METHODS:
        core = m in METHODS
        for ds in DATASETS:
            cats = list(load_split(ds, 1, cfg["seeds"][0])["categories"])
            for k in cfg["shots"]:
                per_seed = {x: [] for x in METRICS}
                per_cat = {c: {x: [] for x in METRICS} for c in cats}
                profile = []
                for s in cfg["seeds"]:
                    vals = {x: [] for x in METRICS}
                    for c in cats:
                        p = result_path(m, ds, k, s, c)
                        if not p.exists():
                            if core:
                                missing.append(f"{m}|{ds}|{c}|{k}|{s}")
                            continue
                        r = json.loads(p.read_text(encoding="utf-8"))
                        for x in METRICS:
                            vals[x].append(r["metrics"][x])
                            per_cat[c][x].append(r["metrics"][x])
                        profile.append(r["profile"])
                    if all(len(v) == len(cats) for v in vals.values()):
                        for x in METRICS:
                            per_seed[x].append(float(np.mean(vals[x])))
                if len(per_seed["image_auroc"]) == len(cfg["seeds"]):
                    summary.setdefault(m, {}).setdefault(ds, {})[f"k{k}"] = {
                        "mean": {x: float(np.mean(per_seed[x])) for x in METRICS},
                        "std": {x: float(np.std(per_seed[x], ddof=1)) for x in METRICS},
                        "per_seed": per_seed,
                        "per_category_mean": {c: {x: float(np.mean(v[x])) for x in METRICS} for c, v in per_cat.items()},
                        "latency_ms_mean": float(np.mean([p["approx_latency_ms_per_image"] for p in profile])),
                        "peak_vram_gb_max": float(np.max([p["peak_vram_allocated_gb_fit_and_score"] or 0 for p in profile]))}
    return summary, missing


def main() -> None:
    log = get_logger("finalize_baselines")
    cfg = load_config(CONFIG_EXPERIMENTS / "phase2_protocol.yaml")
    atomic_write_json(RESULTS / "baseline_availability.json", availability())
    summary, missing = aggregate(cfg, log)
    sens = {m: sorted(summary.get(m, {})) for m in SENSITIVITY_METHODS}
    n_units = len(METHODS) * sum(len(load_split(ds, 1, 42)["categories"]) for ds in DATASETS) * len(cfg["shots"]) * len(cfg["seeds"])
    atomic_write_json(BASELINE_RESULTS / "summary.json", {"summary": summary, "n_units_expected": n_units,
                                                          "n_units_missing": len(missing), "missing": missing[:200],
                                                          "core_methods": list(METHODS), "sensitivity_methods_present": sens,
                                                          "environment": environment_fingerprint(),
                                                          "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info(f"baselines: {n_units - len(missing)}/{n_units} units present")
    if not missing:
        record_task("2.4", "[DONE]",
                    evidence=(f"{len(METHODS)} baseline variants (PatchCore, AnomalyDINO S/B x agnostic/no-aug, SubspaceAD-B, "
                              f"WinCLIP+, DuoAD-B) x 3 datasets (MVTec AD, VisA, MPDD) x 4 K x 5 seeds = {n_units} "
                              "category-level metrics.json files; availability and provenance recorded."),
                    files=["outputs/results/baselines/", "outputs/results/baseline_availability.json",
                           "src/fsiad/baselines/", "src/fsiad/evaluation/baseline_runner.py"], log=log)


if __name__ == "__main__":
    main()
