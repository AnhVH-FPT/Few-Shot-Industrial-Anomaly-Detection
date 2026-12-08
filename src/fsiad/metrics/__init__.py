"""Unified, pre-registered metric suite (Phase 2, Step 2.1).

core        image metrics, histogram P-AUROC / AUPRO at native resolution (PixelStats)
stratified  P3 defect-size bins and defect-type AUROC
calibration P4 normalization, split-conformal and conformal-risk-control thresholds, FAR / area
stats       Wilcoxon signed-rank (pratt), Holm-Bonferroni, bootstrap CI, rank-biserial
profiler    latency / peak-VRAM measurement (CUDA events)
evaluate    category bundle + atomic metrics.json writer
"""
from .core import (N_BINS, PixelStats, PixelStatsAccumulator, aupro, aupro_from_stats, compute_pixel_stats,
                   image_metrics, pixel_auroc, pixel_auroc_from_stats, pro_curve)
from .evaluate import evaluate_category, patch_map_to_pixels, write_metrics_json
from .stratified import SIZE_BINS, defect_type_auroc, size_bin_of, stratified_image_auroc, stratified_pixel_metrics

__all__ = ["N_BINS", "PixelStats", "PixelStatsAccumulator", "aupro", "aupro_from_stats", "compute_pixel_stats",
           "image_metrics", "pixel_auroc", "pixel_auroc_from_stats", "pro_curve", "evaluate_category",
           "patch_map_to_pixels", "write_metrics_json", "SIZE_BINS", "defect_type_auroc", "size_bin_of",
           "stratified_image_auroc", "stratified_pixel_metrics"]
