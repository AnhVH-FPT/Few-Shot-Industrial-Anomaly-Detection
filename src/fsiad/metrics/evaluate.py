"""Category-level evaluation bundle and the metrics.json writer used by every method.

``evaluate_category`` turns image scores and native-resolution anomaly maps into the full
pre-registered metric set (image metrics, P-AUROC, AUPRO@0.3, P3 stratification, defect-type
AUROC). ``write_metrics_json`` stores it atomically with run metadata and the environment.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..utils.atomic_io import atomic_write_json
from ..utils.seeding import environment_fingerprint
from .core import N_BINS, aupro_from_stats, compute_pixel_stats, image_metrics, pixel_auroc_from_stats
from .stratified import defect_type_auroc, stratified_image_auroc, stratified_pixel_metrics

SCHEMA_VERSION = 1
GAUSSIAN_SIGMA = 4.0  # fixed in the pre-registration (Section 2.5)


def patch_map_to_pixels(patch_scores: np.ndarray, out_hw: tuple[int, int], sigma: float = GAUSSIAN_SIGMA) -> np.ndarray:
    """Bilinear upsampling of a patch-score grid to (H, W) followed by Gaussian smoothing."""
    up = cv2.resize(np.asarray(patch_scores, np.float32), (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(up, (0, 0), sigmaX=sigma, sigmaY=sigma) if sigma > 0 else up


def evaluate_category(labels: Sequence[int], image_scores: Sequence[float], masks: Sequence[np.ndarray],
                      maps: Sequence[np.ndarray], defect_types: Sequence[str] | None = None,
                      fpr_limit: float = 0.3, n_bins: int = N_BINS) -> dict:
    st = compute_pixel_stats(masks, maps, n_bins)
    out = dict(image_metrics(labels, image_scores))
    out["pixel_auroc"] = pixel_auroc_from_stats(st)
    out["aupro"] = aupro_from_stats(st, fpr_limit)
    out["p3_pixel_by_region_size"] = stratified_pixel_metrics(st, fpr_limit)
    out["p3_image_by_defect_area"] = stratified_image_auroc(labels, image_scores, st.image_defect_frac)
    if defect_types is not None:
        out["defect_type_auroc"] = defect_type_auroc(labels, image_scores, defect_types)
    out["n_images"] = len(labels)
    out["n_regions"] = int(len(st.region_area))
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def write_metrics_json(path: str | Path, *, method: str, dataset: str, category: str, k: int, seed: int,
                       config: dict, metrics: dict, profile: dict | None = None) -> Path:
    payload = {"schema_version": SCHEMA_VERSION, "method": method, "dataset": dataset, "category": category,
               "k": int(k), "seed": int(seed), "config": config, "config_hash": config_hash(config),
               "metrics": metrics, "profile": profile, "environment": environment_fingerprint(),
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return atomic_write_json(path, payload)
