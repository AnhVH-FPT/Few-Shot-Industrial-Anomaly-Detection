"""Latency and peak-VRAM profiler (H4; pre-registration Section 4.1).

Protocol: batch 1, warm-up images excluded, CUDA events around the timed call, device synchronized,
peak *allocated* memory from torch.cuda.max_memory_allocated after resetting peak statistics.
Disk I/O must stay outside the profiled callable. Falls back to perf_counter timing on CPU.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable

import numpy as np

from ..utils.seeding import environment_fingerprint


def profile_callable(fn: Callable[[Any], Any], inputs: Iterable[Any], warmup: int = 10, repeats: int = 50,
                     device: str = "cuda") -> dict:
    """Time ``fn(x)`` over ``inputs`` (cycled as needed) and record peak memory."""
    import torch

    items = list(inputs)
    if not items:
        raise ValueError("no inputs to profile")
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    get = lambda i: items[i % len(items)]  # noqa: E731
    with torch.inference_mode():
        for i in range(warmup):
            fn(get(i))
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times_ms = []
        for i in range(repeats):
            x = get(warmup + i)
            if use_cuda:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                fn(x)
                end.record()
                torch.cuda.synchronize()
                times_ms.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                fn(x)
                times_ms.append((time.perf_counter() - t0) * 1e3)
    t = np.asarray(times_ms)
    out = {"device": "cuda" if use_cuda else "cpu", "warmup": warmup, "repeats": repeats,
           "latency_ms": {"mean": float(t.mean()), "std": float(t.std(ddof=1)) if t.size > 1 else 0.0,
                          "p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95))},
           "images_per_second": float(1e3 / t.mean()) if t.mean() > 0 else float("inf"),
           "peak_vram_allocated_mb": None, "peak_vram_reserved_mb": None, "environment": environment_fingerprint()}
    if use_cuda:
        out["peak_vram_allocated_mb"] = float(torch.cuda.max_memory_allocated() / 2**20)
        out["peak_vram_reserved_mb"] = float(torch.cuda.max_memory_reserved() / 2**20)
    return out
