"""Phase 2 / Step 2.2: frozen DINOv2 feature cache (support + val_normal only) and backbone-weight provenance.

Usage (from repository root):
    python scripts/experiments/build_feature_cache.py --auto-resume
"""
from __future__ import annotations

import argparse
import hashlib
import time

import _bootstrap  # noqa: F401
import torch

from fsiad.backbones.dinov2 import VARIANTS, DINOv2Extractor, preprocess_short_side
from fsiad.data.splits import load_split
from fsiad.features.cache import LAYER_SETS, FeatureCache
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json, cleanup_stale_tmp
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, CONFIG_EXPERIMENTS, FEATURES, RESULTS, TORCH_HUB, WEIGHTS, rel
from fsiad.utils.seeding import environment_fingerprint, seed_everything

DATASETS = ("mvtec_ad", "visa")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def backbone_provenance() -> dict:
    expected = {}
    for line in (WEIGHTS / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.lstrip("*")] = digest
    files = {}
    for p in sorted((TORCH_HUB / "checkpoints").glob("*.pth")) + sorted((WEIGHTS / "open_clip").glob("*.pt")):
        d = sha256_file(p)
        files[p.name] = {"path": rel(p), "sha256": d, "bytes": p.stat().st_size,
                         "listed_in_SHA256SUMS": p.name in expected, "matches_SHA256SUMS": expected.get(p.name) == d}
    code = hashlib.sha256()
    code_dir = TORCH_HUB / "facebookresearch_dinov2_main"
    for p in sorted(code_dir.rglob("*.py")):
        code.update(p.relative_to(code_dir).as_posix().encode())
        code.update(p.read_bytes())
    return {"weights": files, "dinov2_code_dir": rel(code_dir), "dinov2_code_sha256": code.hexdigest(),
            "sources": {"dinov2": "github.com/facebookresearch/dinov2 + dl.fbaipublicfiles.com",
                        "wide_resnet50_2": "download.pytorch.org/models/wide_resnet50_2-95faca4d.pth (torchvision IMAGENET1K_V1)",
                        "open_clip": "github.com/mlfoundations/open_clip release v0.2-weights (ViT-B-16-plus-240, laion400m_e32)"},
            "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def cached_images(seeds, k_max) -> list[tuple[str, str, str]]:
    """Unique (dataset, category, image) triples over supports (K = k_max) and val_normal pools of all seeds."""
    seen, out = set(), []
    for ds in DATASETS:
        for seed in seeds:
            sp = load_split(ds, k_max, seed)
            for cat, rec in sp["categories"].items():
                for img in list(rec["support"]) + list(rec["val_normal"]):
                    if img not in seen:
                        seen.add(img)
                        out.append((ds, cat, img))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(CONFIG_EXPERIMENTS / "phase2_protocol.yaml"))
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--variants", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    bcfg = cfg["feature_cache_build"]
    log = get_logger("feature_cache")
    seed_everything(0)
    cleanup_stale_tmp(FEATURES)

    prov = backbone_provenance()
    atomic_write_json(RESULTS / "backbone_provenance.json", prov)
    bad = [n for n, r in prov["weights"].items() if r["listed_in_SHA256SUMS"] and not r["matches_SHA256SUMS"]]
    if bad:
        raise SystemExit(f"weight checksum mismatch: {bad}")
    log.info(f"backbone provenance written; {len(prov['weights'])} weight files hashed")

    images = cached_images(cfg["seeds"], bcfg["k_max"])
    variants = args.variants or bcfg["variants"]
    state = ResumableState(CHECKPOINTS / "feature_cache.state.json", resume=args.auto_resume,
                           meta={"variants": variants, "resolution": bcfg["resolution"]})
    stats = {}
    for variant in variants:
        assert variant in VARIANTS
        cache = FeatureCache(variant, bcfg["resolution"], bcfg["preprocessing"])
        sets = LAYER_SETS[variant]
        union = tuple(sorted({l for ls in sets.values() for l in ls}))
        todo = [x for x in images if not state.is_done(f"{variant}|{x[2]}")]
        log.info(f"{variant}: {len(images)} images, {len(todo)} pending, layer sets {list(sets)}")
        if not todo:
            continue
        ext = DINOv2Extractor(variant, layers=union, half=cfg["fp16"])
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for i, (ds, cat, img) in enumerate(todo):
            x = preprocess_short_side(img, bcfg["resolution"])
            for name, ls in sets.items():
                cache.put(img, name, ext.fused(x, ls)[0])
            state.mark_done(f"{variant}|{img}", info={"dataset": ds, "category": cat})
            if (i + 1) % 250 == 0:
                log.info(f"{variant}: {i + 1}/{len(todo)} images cached")
        stats[variant] = {"images": len(todo), "seconds": round(time.time() - t0, 1),
                          "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        del ext
        torch.cuda.empty_cache()

    size = sum(p.stat().st_size for p in FEATURES.rglob("*.pt"))
    summary = {"variants": variants, "resolution": bcfg["resolution"], "preprocessing": bcfg["preprocessing"],
               "layer_sets": {v: LAYER_SETS[v] for v in variants}, "n_images": len(images),
               "n_entries": sum(1 for _ in FEATURES.rglob("*.pt")), "disk_gb": round(size / 2**30, 2),
               "run_stats": stats, "scope": "support (K = 8, nested) and val_normal images of all seeds; no test images",
               "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(RESULTS / "feature_cache_summary.json", summary)
    log.info(f"feature cache complete: {summary['n_entries']} entries, {summary['disk_gb']} GB")
    record_task("2.2", "[DONE]",
                evidence=(f"DINOv2 {', '.join(variants)} feature cache at {bcfg['resolution']} px: {len(images)} support/val_normal "
                          f"images x 3 layer sets = {summary['n_entries']} fp16 entries ({summary['disk_gb']} GB); "
                          f"weights verified against SHA256SUMS; no test image cached."),
                files=["outputs/features/", "outputs/results/backbone_provenance.json",
                       "outputs/results/feature_cache_summary.json", "src/fsiad/features/"], log=log)


if __name__ == "__main__":
    main()
