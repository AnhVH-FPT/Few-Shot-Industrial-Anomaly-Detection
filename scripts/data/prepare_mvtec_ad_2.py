"""Task 5.7: extract MVTec AD 2, build the manifest, the fixed image sets of H6 and the few-shot splits, and audit the files.

Image sets (plan v6, Section 12.2), decided by folder and by the lighting label in the file name only:
  primary_normal         validation/good and test_public/good, regular lighting
  lighting_shift_normal  validation/good and test_public/good, any other lighting
  primary_anomalous      test_public/bad, regular lighting
The private test folders have no public labels and are not extracted. Validation images count as locked test data here,
so they get split = "test" in the manifest. Supports come only from train/good.

Usage (from repository root):
    python scripts/data/prepare_mvtec_ad_2.py --auto-resume
"""
from __future__ import annotations

import argparse
import os
import re
import tarfile
import time
from collections import Counter

import _bootstrap  # noqa: F401

from fsiad.data.audit import audit_dataset
from fsiad.data.manifest import Sample, write_manifest
from fsiad.data.splits import file_sha256, generate_splits
from fsiad.reporting.checklist import record_task
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_DATA, DATA_ARCHIVES, PROJECT_ROOT, RESULTS, SPLITS, absolute

DS = "mvtec_ad_2"
RAW = absolute(f"data/raw/{DS}")
ARCHIVE = DATA_ARCHIVES / DS / "mvtec_ad_2.tar.gz"
MANIFEST = f"data/processed/manifests/{DS}.csv"
MEMBER = re.compile(r"mvtec_ad_2/([a-z_]+)/(train/good|validation/good|test_public/(?:good|bad|ground_truth/bad))/(\d+_[a-z0-9_]+\.png)")
NAME = re.compile(r"\d+_(regular|overexposed|underexposed|shift_\d)\.png")


def extract(log) -> int:
    """Only regular files with an expected name are written, so a member can never leave data/raw/mvtec_ad_2."""
    n, done, skipped = 0, RAW / ".extracted", Counter()
    if done.exists():
        return 0
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for m in tar:
            hit = MEMBER.fullmatch(m.name)
            if not m.isreg() or not hit:
                skipped["folders" if m.isdir() else "/".join(m.name.split("/")[2:3]) or m.name] += 1
                continue
            out = RAW / hit[1] / hit[2] / hit[3]
            if out.exists() and out.stat().st_size == m.size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".png.tmp")
            with open(tmp, "wb") as fh:
                fh.write(tar.extractfile(m).read())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, out)
            n += 1
    done.write_text("complete\n", encoding="utf-8")
    log.info(f"extracted {n} files; not extracted: {dict(skipped)}")
    return n


def lighting(path) -> str:
    m = NAME.fullmatch(path.name)
    if not m:
        raise SystemExit(f"unexpected file name: {path}")
    return m[1]


def build_rows(groups: dict) -> tuple[list[Sample], dict]:
    rows, sets = [], {}
    rel = lambda p: p.resolve().relative_to(PROJECT_ROOT).as_posix()  # noqa: E731
    for group, cats in groups.items():
        for cat in cats:
            d, s = RAW / cat, {"primary_normal": [], "lighting_shift_normal": [], "primary_anomalous": [], "counts": {}}
            for p in sorted((d / "train/good").glob("*.png")):
                if lighting(p) != "regular":
                    raise SystemExit(f"training image without regular lighting: {p}")
                rows.append(Sample(DS, cat, "train", 0, "good", rel(p), "", group))
            for folder in ("validation/good", "test_public/good"):
                for p in sorted((d / folder).glob("*.png")):
                    rows.append(Sample(DS, cat, "test", 0, "good", rel(p), "", group))
                    s["primary_normal" if lighting(p) == "regular" else "lighting_shift_normal"].append(rel(p))
            for p in sorted((d / "test_public/bad").glob("*.png")):
                mask = d / "test_public/ground_truth/bad" / f"{p.stem}_mask.png"
                rows.append(Sample(DS, cat, "test", 1, "bad", rel(p), rel(mask) if mask.exists() else "", group))
                if lighting(p) == "regular":
                    s["primary_anomalous"].append(rel(p))
            s["counts"] = {f: len(list((d / f).glob("*.png"))) for f in ("train/good", "validation/good", "test_public/good", "test_public/bad")}
            sets[cat] = s
    return sorted(rows, key=lambda r: (r.category, r.split, r.label, r.image)), dict(sorted(sets.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("prepare_mvtec_ad_2")
    if not (DATA_ARCHIVES / DS / "SHA256SUMS.txt").exists():
        raise SystemExit("download incomplete; run scripts/data/download_mvtec_ad_2.py --auto-resume")
    extract(log)
    cfg, proto = load_config(CONFIG_DATA / "datasets.yaml")[DS], load_config(CONFIG_DATA / "fewshot_protocol.yaml")
    rows, sets = build_rows(cfg["categories"])
    mismatch = {c: (list(s["counts"].values()), cfg["reference_counts"][c]) for c, s in sets.items()
                if list(s["counts"].values()) != cfg["reference_counts"][c]}
    write_manifest(rows, MANIFEST)
    audit = audit_dataset(rows, f"outputs/checkpoints/data/audit_{DS}.state.json", resume=args.auto_resume, logger=log)
    files = generate_splits(DS, rows, proto["shots"], proto["seeds"], proto["val_normal_size"], SPLITS, MANIFEST, resume=args.auto_resume)
    atomic_write_json(SPLITS / DS / "index.json",
                      {"protocol": proto, "files": {p.relative_to(PROJECT_ROOT).as_posix(): file_sha256(p) for p in sorted(files)}})
    atomic_write_json(SPLITS / DS / "image_sets.json", {"rule": "plan v6, Section 12.2", "manifest_sha256": file_sha256(MANIFEST), "categories": sets})
    issues = [i for a in audit.values() for i in a["issues"]]
    n_sets = {n: sum(len(s[n]) for s in sets.values()) for n in ("primary_normal", "lighting_shift_normal", "primary_anomalous")}
    atomic_write_json(RESULTS / "mvtec_ad_2_audit.json", {
        "dataset": DS, "license": cfg["license"], "source": cfg["source_url"], "record": cfg["record"], "n_images": len(rows),
        "n_split_files": len(files), "issues": issues, "count_mismatches": mismatch, "image_set_sizes": n_sets,
        "per_category": {c: {**s["counts"], **{n: len(s[n]) for n in n_sets}, "image_sizes": audit[c]["image_sizes"]} for c, s in sets.items()},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info(f"MVTec AD 2: {len(rows)} images, {len(issues)} issues, count mismatches {mismatch}, image sets {n_sets}")
    if issues or mismatch:
        raise SystemExit("stop and report to the PI before any score is computed (plan v6, Section 12.5)")
    record_task("5.7", "[DONE]", evidence=(
        f"MVTec AD 2 (CC BY-NC-SA 4.0, downloaded with PI permission 2026-12-07): {len(rows)} public images in {len(sets)} categories, "
        f"counts equal the published table, 0 integrity issues; {len(files)} split files; image sets: {n_sets['primary_normal']} primary "
        f"normal, {n_sets['lighting_shift_normal']} lighting-shift normal, {n_sets['primary_anomalous']} primary anomalous."),
        files=[MANIFEST, f"data/splits/{DS}/", "outputs/results/mvtec_ad_2_audit.json", "scripts/data/download_mvtec_ad_2.py",
               "scripts/data/prepare_mvtec_ad_2.py"], log=log)


if __name__ == "__main__":
    main()
