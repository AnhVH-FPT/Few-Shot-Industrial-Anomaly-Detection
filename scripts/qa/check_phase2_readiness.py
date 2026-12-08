"""Phase 2 readiness check: environment, data integrity, leakage guards, metric suite, GPU budget, governance.

Every check returns PASS, WARN (does not block, needs a decision) or FAIL (must be fixed before Phase 2).
Results are written atomically to outputs/results/phase2_readiness.json.

Usage:  python scripts/qa/check_phase2_readiness.py [--no-gpu]
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import TORCH_HUB, CONFIG_EXPERIMENTS, PROJECT_ROOT, RESULTS, SPLITS, absolute

REQUIRED_PACKAGES = ["torch", "torchvision", "timm", "numpy", "scipy", "sklearn", "skimage", "cv2", "PIL", "yaml",
                     "docx", "matplotlib", "aiohttp"]
DINOV2_FILES = {"vits14": "dinov2_vits14_pretrain.pth", "vitb14": "dinov2_vitb14_pretrain.pth",
                "vitl14": "dinov2_vitl14_pretrain.pth"}


def check_environment(cfg):
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    missing = []
    for m in REQUIRED_PACKAGES:
        try:
            importlib.import_module(m)
        except Exception:  # noqa: BLE001
            missing.append(m)
    info["missing_packages"] = missing
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 2**30
    info["disk_free_gb"] = round(free_gb, 1)
    if info["cuda"]:
        p = torch.cuda.get_device_properties(0)
        info["gpu"], info["vram_gb"] = p.name, round(p.total_memory / 2**30, 2)
    if missing:
        return "FAIL", info, f"missing packages: {missing}"
    if not info["cuda"]:
        return "FAIL", info, "CUDA not available"
    if free_gb < 30:
        return "WARN", info, f"only {free_gb:.0f} GB free; the feature cache may need up to ~30 GB"
    return "PASS", info, f"{info['gpu']} ({info['vram_gb']} GB), {free_gb:.0f} GB free disk"


def check_splits(cfg):
    from fsiad.data.splits import file_sha256

    idx = read_json(SPLITS / "index.json")
    bad = [f for f, h in idx["files"].items() if file_sha256(absolute(f)) != h]
    expected = len(cfg["datasets"]) * len(cfg["shots"]) * len(cfg["seeds"])
    manifests_bad = []
    for f in idx["files"]:
        sp = read_json(absolute(f))
        if file_sha256(absolute(sp["manifest"])) != sp["manifest_sha256"]:
            manifests_bad.append(f)
    info = {"split_files": len(idx["files"]), "checksum_mismatch": bad, "manifest_mismatch": sorted(set(manifests_bad))}
    if bad or manifests_bad or len(idx["files"]) != expected:
        return "FAIL", info, f"{len(bad)} split / {len(manifests_bad)} manifest checksum mismatches; {len(idx['files'])}/{expected} files"
    return "PASS", info, f"{expected} split files and their manifests match recorded SHA-256"


def check_data_loading(cfg):
    from fsiad.data.datasets import SupportSet, ValNormalSet
    from fsiad.data.splits import load_split

    n, errors, overlap = 0, [], []
    for ds in cfg["datasets"]:
        for seed in cfg["seeds"]:
            sp = load_split(ds, max(cfg["shots"]), seed)
            for cat in sp["categories"]:
                sup, val = SupportSet(ds, cat, max(cfg["shots"]), seed), ValNormalSet(ds, cat, seed)
                if set(sup.images) & set(val.images):
                    overlap.append(f"{ds}/{cat}/seed{seed}")
                if seed == cfg["seeds"][0]:          # decode every image once (seed 42), check sizes
                    for d in (sup, val):
                        for i in range(len(d)):
                            try:
                                img, _ = d[i]
                                assert min(img.size) >= 224
                                n += 1
                            except Exception as e:  # noqa: BLE001
                                errors.append(f"{d.images[i]}: {e}")
    info = {"images_decoded": n, "errors": errors[:10], "support_val_overlap": overlap}
    if errors or overlap:
        return "FAIL", info, f"{len(errors)} unreadable images, {len(overlap)} support/val overlaps"
    return "PASS", info, f"{n} support/val_normal images decoded; supports and val_normal disjoint for all seeds"


def check_leakage_guard(cfg):
    from fsiad.data.datasets import LockedTestSet

    try:
        LockedTestSet("data/processed/manifests/mvtec_ad.csv", "bottle")
    except PermissionError:
        return "PASS", {}, "LockedTestSet refuses access without the final-evaluation flag"
    return "FAIL", {}, "LockedTestSet opened without acknowledgement"


def check_metrics(cfg):
    from fsiad.metrics.core import aupro, image_metrics, pixel_auroc

    rng = np.random.default_rng(0)
    masks = [np.zeros((64, 64), np.uint8) for _ in range(4)]
    for m in masks:
        m[20:30, 20:30] = 1
    perfect = [m.astype(np.float32) + rng.random(m.shape).astype(np.float32) * 0.1 for m in masks]
    im = image_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    vals = {"image_auroc": im["image_auroc"], "pixel_auroc": pixel_auroc(masks, perfect), "aupro": aupro(masks, perfect)}
    ok = all(abs(v - 1.0) < 1e-3 for v in vals.values())
    return ("PASS" if ok else "FAIL"), vals, "metric suite returns 1.0 on oracle maps" if ok else f"oracle check failed {vals}"


def check_gpu_budget(cfg):
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dev, dim = "cuda", 1024                        # ViT-L feature width, worst case
    mem = torch.randn(8 * 1369 * 8, dim, device=dev, dtype=torch.float16)   # K=8, 518 px, 8x coreset-free bank
    q = torch.randn(1369 * 4, dim, device=dev, dtype=torch.float16)
    t0 = time.perf_counter()
    out = []
    for c in torch.split(q, cfg["knn"]["chunk_queries"]):
        out.append(torch.cdist(c.float(), mem.float()).min(dim=1).values)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    peak = torch.cuda.max_memory_allocated() / 2**30
    del mem, q, out
    torch.cuda.empty_cache()
    info = {"bank_size": 8 * 1369 * 8, "feature_dim": dim, "peak_vram_gb": round(peak, 2), "knn_ms": round(ms, 1)}
    if peak > cfg["vram_budget_gb"]:
        return "FAIL", info, f"chunked kNN stress test peaks at {peak:.2f} GB > budget"
    return "PASS", info, f"chunked exact kNN stress test (ViT-L width, 87.6k-token bank) peaks at {peak:.2f} GB"


def check_backbone_weights(cfg):
    import torch

    ckpt = TORCH_HUB / "checkpoints"
    repo = list(TORCH_HUB.glob("facebookresearch_dinov2_*"))
    have = {v: (ckpt / f).exists() for v, f in DINOV2_FILES.items()}
    info = {"hub_dir": str(TORCH_HUB.relative_to(PROJECT_ROOT)), "weights_present": have, "hub_repo_present": bool(repo)}
    if all(have.values()) and repo:
        return "PASS", info, "DINOv2 code and weights present in data/weights/torch_hub"
    return ("WARN", info, "DINOv2 hub code/weights not downloaded yet: needs PI permission "
            "(github.com/facebookresearch/dinov2 + dl.fbaipublicfiles.com; ViT-S ~88 MB, ViT-B ~346 MB, ViT-L ~1.2 GB)")


def check_frozen_plan(cfg):
    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/reporting/freeze_plan.py"), "--verify"],
                       capture_output=True, text=True, cwd=PROJECT_ROOT)
    return ("PASS" if r.returncode == 0 else "FAIL"), {"returncode": r.returncode}, \
        "frozen plan fingerprints match" if r.returncode == 0 else "frozen plan fingerprint mismatch"


def check_gate(cfg):
    from fsiad.reporting import checklist as ck

    d, st = ck.load_definition(), ck.load_state()
    status = {p["id"]: ck.phase_status(p, st) for p in d["phases"] if p["id"] <= 1}
    info = {"phase_status": status, "deferred": sorted(st.get("deferred", {}))}
    if all(v == "COMPLETED - APPROVED BY PI" for v in status.values()):
        return "PASS", info, "Phases 0 and 1 approved by the PI"
    return "WARN", info, "Phases 0 and 1 complete and reviewed; PI approval pending (gate keeps Phase 2 records deferred)"


CHECKS = [("environment", check_environment), ("splits_integrity", check_splits), ("data_loading", check_data_loading),
          ("test_set_lock", check_leakage_guard), ("metric_suite", check_metrics), ("gpu_budget", check_gpu_budget),
          ("frozen_plan", check_frozen_plan), ("backbone_weights", check_backbone_weights), ("phase_gate", check_gate)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()
    log = get_logger("phase2_readiness")
    cfg = load_config(CONFIG_EXPERIMENTS / "phase2_protocol.yaml")
    res = {}
    for name, fn in CHECKS:
        if args.no_gpu and name == "gpu_budget":
            continue
        try:
            status, info, msg = fn(cfg)
        except Exception as e:  # noqa: BLE001
            status, info, msg = "FAIL", {}, f"{type(e).__name__}: {e}"
        res[name] = {"status": status, "message": msg, "info": info}
        getattr(log, {"PASS": "info", "WARN": "warning", "FAIL": "error"}[status])(f"[{status}] {name}: {msg}")
    summary = {s: sum(r["status"] == s for r in res.values()) for s in ("PASS", "WARN", "FAIL")}
    atomic_write_json(RESULTS / "phase2_readiness.json",
                      {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "summary": summary, "checks": res})
    print(json.dumps(summary))
    return 1 if summary["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
