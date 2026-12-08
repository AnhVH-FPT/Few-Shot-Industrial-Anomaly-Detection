"""Phase 2 / Task 2.8 (accepted proposal P0-1): organize MPDD, audit it and create fixed few-shot splits.

MPDD (CC BY-NC-SA 4.0) was downloaded with PI permission (2026-12-02) by scripts/data/download_mpdd.py into
data/archives/mpdd/MPDD (untouched). data/raw/mpdd is a hard-linked view of it (zero extra disk). The splits follow the
same protocol as MVTec AD and VisA (configs/data/fewshot_protocol.yaml) and are indexed in data/splits/mpdd/index.json,
separately from the frozen MVTec AD / VisA index, which is left unchanged.

Usage (from repository root):
    python scripts/data/prepare_mpdd.py --auto-resume
"""
from __future__ import annotations

import argparse
import os
import time

import _bootstrap  # noqa: F401

from fsiad.data.audit import audit_dataset
from fsiad.data.manifest import build_mvtec_manifest, write_manifest
from fsiad.data.splits import file_sha256, generate_splits
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_DATA, DATA_ARCHIVES, PROJECT_ROOT, RESULTS, SPLITS, absolute

RAW = absolute("data/raw/mpdd")
SRC = DATA_ARCHIVES / "mpdd" / "MPDD"
MANIFEST = "data/processed/manifests/mpdd.csv"


def link_tree(log) -> int:
    n = 0
    for p in SRC.rglob("*"):
        if p.is_file():
            q = RAW / p.relative_to(SRC)
            if q.exists():
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, q)
            except OSError:
                q.write_bytes(p.read_bytes())
            n += 1
    log.info(f"raw view: {n} new links under {RAW}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("prepare_mpdd")
    if not (DATA_ARCHIVES / "mpdd" / "SHA256SUMS.txt").exists():
        raise SystemExit("MPDD download incomplete (no SHA256SUMS.txt); run scripts/data/download_mpdd.py --auto-resume")
    link_tree(log)
    cfg = load_config(CONFIG_DATA / "datasets.yaml")["mpdd"]
    proto = load_config(CONFIG_DATA / "fewshot_protocol.yaml")
    rows = build_mvtec_manifest(RAW, cfg["categories"], dataset="mpdd")
    write_manifest(rows, MANIFEST)
    audit = audit_dataset(rows, "outputs/checkpoints/data/audit_mpdd.state.json", resume=args.auto_resume, logger=log)
    files = generate_splits("mpdd", rows, proto["shots"], proto["seeds"], proto["val_normal_size"], SPLITS, MANIFEST,
                            resume=args.auto_resume)
    atomic_write_json(SPLITS / "mpdd" / "index.json",
                      {"protocol": proto, "files": {p.relative_to(PROJECT_ROOT).as_posix(): file_sha256(p) for p in sorted(files)}})
    n_issues = sum(len(c["issues"]) for c in audit.values())
    summary = {"dataset": "mpdd", "license": cfg["license"], "source": cfg["source_url"], "record": cfg["record"],
               "n_images": len(rows), "n_split_files": len(files), "n_issues": n_issues,
               "per_category": {c: {k: (dict(v) if hasattr(v, "items") else v) for k, v in a.items()
                                    if k in ("group", "train_normal", "test_normal", "test_anomalous", "defect_types",
                                             "image_sizes", "masks_checked", "mask_area_pct", "issues")}
                                for c, a in audit.items()},
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(RESULTS / "mpdd_audit.json", summary)
    log.info(f"MPDD: {len(rows)} images, {len(files)} split files, {n_issues} integrity issues")
    if n_issues == 0:
        record_task("2.8", "[DONE]",
                    evidence=(f"MPDD (CC BY-NC-SA 4.0, downloaded with PI permission 2026-12-02): {len(rows)} images in "
                              f"{len(audit)} categories, 0 integrity issues; {len(files)} nested split files with disjoint "
                              "val_normal pools (same protocol as MVTec AD / VisA), indexed in data/splits/mpdd/index.json."),
                    files=["data/processed/manifests/mpdd.csv", "data/splits/mpdd/", "outputs/results/mpdd_audit.json",
                           "scripts/data/download_mpdd.py", "scripts/data/prepare_mpdd.py"], log=log)


if __name__ == "__main__":
    main()
