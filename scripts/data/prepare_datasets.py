"""Organize MVTec AD + VisA, audit integrity, generate fixed few-shot splits.

Usage (from repository root):
    python scripts/data/prepare_datasets.py --auto-resume
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

import _bootstrap  # noqa: F401

from fsiad.data.audit import audit_dataset, compare_reference
from fsiad.data.manifest import build_mvtec_manifest, build_visa_manifest, write_manifest
from fsiad.data.organize import build_visa_mvtec_layout
from fsiad.data.splits import file_sha256, generate_splits
from fsiad.utils.atomic_io import atomic_write_json, cleanup_stale_tmp, read_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_DATA, PROJECT_ROOT, SPLITS, absolute

CKPT = "outputs/checkpoints/data"


def check_raw(paths: dict, log) -> dict:
    """Locate raw datasets; return availability and download guidance if missing."""
    status = {}
    for name, url_hint in (("mvtec_ad", "README.md"), ("visa", "README.md")):
        p = absolute(paths["raw"][name])
        ok = p.is_dir() and any(p.iterdir())
        status[name] = ok
        if not ok:
            log.error(f"{name} not found at {p}. Place the official archive in data/archives/ and run {url_hint}.")
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true", help="resume from checkpoint ledgers")
    ap.add_argument("--skip-hash", action="store_true", help="skip archive SHA-256 (slow on large archives)")
    args = ap.parse_args()
    log = get_logger("prepare_datasets")
    t0 = time.time()
    removed = cleanup_stale_tmp(SPLITS) + cleanup_stale_tmp(PROJECT_ROOT / "data" / "processed")
    if removed:
        log.info(f"removed {removed} stale .tmp files from an interrupted run")
    paths = load_config(CONFIG_DATA / "paths.yaml")
    ds_cfg = load_config(CONFIG_DATA / "datasets.yaml")
    proto = load_config(CONFIG_DATA / "fewshot_protocol.yaml")
    avail = check_raw(paths, log)
    if not all(avail.values()):
        raise SystemExit("missing datasets; see log")

    man_dir = paths["processed"]["manifests"]
    mv_rows = build_mvtec_manifest(paths["raw"]["mvtec_ad"], ds_cfg["mvtec_ad"]["categories"])
    vi_rows = build_visa_manifest(paths["raw"]["visa"], ds_cfg["visa"]["categories"], ds_cfg["visa"]["official_split"])
    write_manifest(mv_rows, f"{man_dir}/mvtec_ad.csv")
    write_manifest(vi_rows, f"{man_dir}/visa.csv")
    log.info(f"manifests: mvtec_ad={len(mv_rows)} rows, visa={len(vi_rows)} rows")

    layout_stats = build_visa_mvtec_layout(vi_rows, paths["processed"]["visa_mvtec_layout"],
                                           f"{CKPT}/visa_layout.state.json", resume=args.auto_resume, logger=log)

    audits = {
        "mvtec_ad": audit_dataset(mv_rows, f"{CKPT}/audit_mvtec_ad.state.json", resume=args.auto_resume, logger=log),
        "visa": audit_dataset(vi_rows, f"{CKPT}/audit_visa.state.json", resume=args.auto_resume, logger=log),
    }
    mismatches = {"mvtec_ad": compare_reference(audits["mvtec_ad"], ds_cfg["mvtec_ad"]["reference_counts"])}

    split_files = []
    for ds, rows in (("mvtec_ad", mv_rows), ("visa", vi_rows)):
        split_files += generate_splits(ds, rows, proto["shots"], proto["seeds"], proto["val_normal_size"],
                                       paths["splits"], f"{man_dir}/{ds}.csv", resume=args.auto_resume)
    index = {p.relative_to(PROJECT_ROOT).as_posix(): file_sha256(p) for p in sorted(split_files)}
    atomic_write_json(absolute(paths["splits"]) / "index.json", {"protocol": proto, "files": index})
    log.info(f"splits: {len(split_files)} files")

    meta_path = absolute("outputs/results/dataset_audit.json")
    prev = read_json(meta_path, default={}) or {}
    arch_hash = prev.get("meta", {}).get("archive_sha256", {})
    if not args.skip_hash:
        for ds in ("mvtec_ad", "visa"):
            if ds not in arch_hash:
                p = absolute(paths["archives_dir"]) / ds_cfg[ds]["archive"]
                if p.exists():
                    log.info(f"hashing {p.name} ...")
                    arch_hash[ds] = file_sha256(p)
    meta = {"archive_sha256": arch_hash, "n_split_files": len(split_files), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(meta_path, {"meta": meta, "mismatches": mismatches, "audits": audits})

    from fsiad.utils.atomic_io import atomic_write_text

    n_issues = sum(len(c["issues"]) for a in audits.values() for c in a.values())
    ok = not mismatches["mvtec_ad"] and n_issues == 0
    st = "[DONE]" if ok else "[FAILED]"
    log.info(f"dataset preparation finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
