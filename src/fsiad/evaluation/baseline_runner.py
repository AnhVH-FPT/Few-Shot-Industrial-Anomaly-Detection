"""Final-evaluation entry point for the Phase 2 baselines (the only code that reads the locked test splits).

For each (method, dataset, category) the test images are loaded once through ``LockedTestSet`` and turned into
support-independent features (``prepare_test``); then, for every K and seed of the fixed splits, the method is
fitted on the K support images only and scored. Patch-score grids are upsampled to the native ground-truth
resolution and smoothed (sigma_G = 4) by the shared harness, and the full pre-registered metric set is written
atomically per category to

    outputs/results/baselines/<method>/<dataset>/k<K>/seed<seed>/<category>.json

No result of this module is ever used for selection (CLAUDE.md §3); baselines run with fixed published settings.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from ..data.datasets import LockedTestSet
from ..data.splits import load_split
from ..metrics.evaluate import evaluate_category, patch_map_to_pixels, write_metrics_json
from ..utils.checkpoint import ResumableState
from ..utils.paths import CHECKPOINTS, RESULTS, absolute
from ..utils.seeding import seed_everything

BASELINE_RESULTS = RESULTS / "baselines"
MANIFESTS = {"mvtec_ad": "data/processed/manifests/mvtec_ad.csv", "visa": "data/processed/manifests/visa.csv",
             "mpdd": "data/processed/manifests/mpdd.csv",
             "mvtec_ad_2": "data/processed/manifests/mvtec_ad_2.csv"}   # MPDD added in Phase 2 (task 2.8)


def load_rgb(relpath: str) -> np.ndarray:
    return np.asarray(Image.open(absolute(relpath)).convert("RGB"))


def load_test_category(dataset: str, category: str) -> dict:
    ts = LockedTestSet(MANIFESTS[dataset], category, i_am_final_evaluation=True)
    images, masks, labels, types, paths = [], [], [], [], []
    for i in range(len(ts)):
        img, mask, label, path = ts[i]
        images.append(np.asarray(img))
        masks.append(np.asarray(mask, np.uint8))
        labels.append(int(label))
        types.append(ts.rows[i].defect_type)
        paths.append(path)
    return {"images": images, "masks": masks, "labels": labels, "defect_types": types, "paths": paths}


def result_path(method: str, dataset: str, k: int, seed: int, category: str):
    return BASELINE_RESULTS / method / dataset / f"k{k}" / f"seed{seed}" / f"{category}.json"


def compute_unit(method, test: dict, test_repr, category: str, support_paths: list[str], seed: int,
                 prep_seconds_per_image: float = 0.0) -> tuple[dict, dict, dict]:
    """Fit on the given supports, score the prepared test set and compute the metric bundle (no file I/O)."""
    seed_everything(seed)
    supports = [load_rgb(p) for p in support_paths]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    method.fit(supports, category, seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = method.score(test_repr)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_score = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    maps = [patch_map_to_pixels(m, msk.shape) for m, msk in zip(out.patch_maps, test["masks"])]
    metrics = evaluate_category(test["labels"], out.image_scores, test["masks"], maps, test["defect_types"])
    profile = {"fit_seconds": t_fit, "score_seconds_per_image": t_score / len(maps),
               "test_feature_seconds_per_image": prep_seconds_per_image,
               "approx_latency_ms_per_image": 1e3 * (t_score / len(maps) + prep_seconds_per_image),
               "peak_vram_allocated_gb_fit_and_score": peak,
               "note": "timings exclude disk I/O; test features are computed once per category"}
    cfg = dict(method.config())
    cfg.update(out.extra)
    return metrics, profile, cfg


def evaluate_unit(method, test: dict, test_repr, dataset: str, category: str, k: int, seed: int,
                  prep_seconds_per_image: float) -> dict:
    support_paths = load_split(dataset, k, seed)["categories"][category]["support"]
    metrics, profile, cfg = compute_unit(method, test, test_repr, category, support_paths, seed, prep_seconds_per_image)
    write_metrics_json(result_path(method.name, dataset, k, seed, category), method=method.name, dataset=dataset,
                       category=category, k=k, seed=seed, config=cfg, metrics=metrics, profile=profile)
    return metrics


def run_method(method, datasets, shots, seeds, auto_resume: bool, log, categories=None) -> None:
    state = ResumableState(CHECKPOINTS / f"baselines_{method.name}.state.json", resume=auto_resume,
                           meta={"method": method.name, "config": method.config()})
    for dataset in datasets:
        cats = list(load_split(dataset, 1, seeds[0])["categories"])
        if categories:
            cats = [c for c in cats if c in categories]
        if hasattr(method, "dataset"):
            method.dataset = dataset
        for category in cats:
            units = [(k, s) for k in shots for s in seeds]
            todo = [(k, s) for k, s in units if not state.is_done(f"{dataset}|{category}|{k}|{s}")]
            if not todo:
                continue
            t0 = time.perf_counter()
            test = load_test_category(dataset, category)
            t1 = time.perf_counter()
            test_repr = method.prepare_test(test["images"], category)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prep = (time.perf_counter() - t1) / len(test["images"])
            log.info(f"{method.name} {dataset}/{category}: {len(test['images'])} test images loaded in "
                     f"{t1 - t0:.0f} s, features {prep * 1e3:.1f} ms/image; {len(todo)} (K, seed) units pending")
            for k, s in todo:
                m = evaluate_unit(method, test, test_repr, dataset, category, k, s, prep)
                state.mark_done(f"{dataset}|{category}|{k}|{s}",
                                info={"image_auroc": m["image_auroc"], "pixel_auroc": m["pixel_auroc"], "aupro": m["aupro"]})
            last = state.info(f"{dataset}|{category}|{todo[-1][0]}|{todo[-1][1]}")
            log.info(f"{method.name} {dataset}/{category} done; last unit I-AUROC {last['image_auroc']:.4f}")
            del test, test_repr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
