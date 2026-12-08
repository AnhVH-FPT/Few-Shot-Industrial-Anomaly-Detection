"""Backward-compatibility shim: metrics now live in ``fsiad.metrics`` (pre-registered suite)."""
from __future__ import annotations

from ..metrics.core import aupro, image_metrics, pixel_auroc

__all__ = ["aupro", "image_metrics", "pixel_auroc"]
