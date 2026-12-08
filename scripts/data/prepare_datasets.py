"""Phase 0 / Step 1: organize MVTec AD + VisA, audit integrity, generate fixed few-shot splits.

Usage (from repository root):
    python scripts/prepare_datasets.py --auto-resume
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
from fsiad.reporting.docx_builder import render_markdown
from fsiad.utils.atomic_io import atomic_write_json, cleanup_stale_tmp, read_json
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_DATA, PROJECT_ROOT, SPLITS, absolute, phase_dir, phase_src

CKPT = "outputs/checkpoints/data"


def check_raw(paths: dict, log) -> dict:
    """Locate raw datasets; return availability and download guidance if missing."""
    status = {}
    for name, url_hint in (("mvtec_ad", "scripts/data/download_datasets.ps1"), ("visa", "scripts/data/download_datasets.ps1")):
        p = absolute(paths["raw"][name])
        ok = p.is_dir() and any(p.iterdir())
        status[name] = ok
        if not ok:
            log.error(f"{name} not found at {p}. Place the official archive in data/archives/ and run {url_hint}.")
    return status


def build_audit_markdown(audits: dict, meta: dict, ds_cfg: dict, proto: dict, mismatches: dict, layout_stats: dict) -> str:
    L: list[str] = []
    L += ["# 1. Purpose and scope", "",
          "This report documents the inventory, organization, and integrity audit of the two benchmark datasets used "
          "throughout the project, and the fixed few-shot support splits that every baseline and proposed method must share. "
          "All numbers below were computed by `scripts/prepare_datasets.py` directly from the files on disk; nothing was "
          "copied from external sources except the reference counts in `configs/data/datasets.yaml`, which are used only as a "
          "consistency check.", ""]
    L += ["# 2. Data provenance", "",
          "| Dataset | Official source | Archive | SHA-256 (first 16 hex) | License |", "|---|---|---|---|---|"]
    for ds in ("mvtec_ad", "visa"):
        L.append(f"| {ds} | {ds_cfg[ds]['source_url']} | `{ds_cfg[ds]['archive']}` | `{meta['archive_sha256'].get(ds, 'n/a')[:16]}` | {ds_cfg[ds]['license']} |")
    L += ["", "Raw archives are kept untouched in `data/archives/`; extracted official trees live in `data/raw/` and are "
          "never modified. VisA is additionally exposed in the MVTec AD directory layout under "
          "`data/processed/visa_mvtec_layout/` using NTFS hard links for images (no extra disk usage) and freshly "
          "binarized 0/255 PNG masks, because the original VisA masks encode defects with small integer values "
          "(observed {0, 1}) rather than 255, which silently breaks loaders that threshold at 128.", ""]
    hl = sum(v.get("hardlink", 0) + v.get("exists", 0) for v in layout_stats.values())
    cp = sum(v.get("copy", 0) for v in layout_stats.values())
    L += [f"VisA layout statistics: {hl} images hard-linked, {cp} images copied (fallback), "
          f"{sum(v.get('masks', 0) for v in layout_stats.values())} masks binarized.", ""]
    L += ["# 3. Unified interface", "",
          "Both datasets are described by a common manifest schema "
          "(`dataset, category, split, label, defect_type, image, mask, group`) stored in "
          "`data/processed/manifests/{mvtec_ad,visa}.csv` with repository-relative paths. VisA uses the official "
          "one-class split `split_csv/1cls.csv`, which is the protocol adopted by most few-shot anomaly detection work.", ""]
    for ds, title in (("mvtec_ad", "MVTec AD"), ("visa", "VisA")):
        a = audits[ds]
        L += [f"# {4 if ds == 'mvtec_ad' else 5}. {title}: per-category audit", "",
              "| Category | Group | Train normal | Test normal | Test anomalous | Distinct defect labels | Masks OK | Image size(s) | Median defect area (%) | Defects < 1% area | Issues |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        tot = Counter()
        for cat, c in a.items():
            sizes = ", ".join(list(c["image_sizes"])[:2]) + (" ..." if len(c["image_sizes"]) > 2 else "")
            L.append(f"| {cat} | {c['group']} | {c['train_normal']} | {c['test_normal']} | {c['test_anomalous']} | "
                     f"{len(c['defect_types'])} | {c['masks_checked']}/{c['test_anomalous']} | {sizes} | "
                     f"{c['mask_area_pct']['median']:.2f} | {c['mask_area_pct']['lt_1pct']} | {len(c['issues'])} |")
            for k in ("train_normal", "test_normal", "test_anomalous", "masks_checked"):
                tot[k] += c[k]
            tot["issues"] += len(c["issues"])
        L.append(f"| **Total** | | **{tot['train_normal']}** | **{tot['test_normal']}** | **{tot['test_anomalous']}** | | "
                 f"**{tot['masks_checked']}/{tot['test_anomalous']}** | | | | **{tot['issues']}** |")
        L.append("")
        ml = sum(c.get("multilevel_masks", 0) for c in a.values())
        if ml:
            L.append(f"Note: {ml} of {tot['masks_checked']} {title} masks contain more than two gray levels (separate defect "
                     "instances encoded with distinct small integers). This is a property of the release format, not "
                     "corruption; all loaders and the MVTec-style view binarize masks with `mask > 0`.")
            L.append("")
        mm = mismatches.get(ds, [])
        if ds == "mvtec_ad":
            L.append("Reference-count check against the counts published with the dataset: "
                     + ("**all 15 categories match exactly.**" if not mm else "**mismatches:** " + "; ".join(mm)))
        else:
            ref = ds_cfg["visa"]["reference_totals"]
            n_norm = tot["train_normal"] + tot["test_normal"]
            ok = n_norm == ref["normal"] and tot["test_anomalous"] == ref["anomalous"]
            L.append(f"Reference-total check (normal {ref['normal']}, anomalous {ref['anomalous']}): observed normal "
                     f"{n_norm}, anomalous {tot['test_anomalous']} — " + ("**match**." if ok else "**MISMATCH**."))
        L.append("")
        L += [f"## Defect-type breakdown ({title})", ""]
        if ds == "visa":
            L += ["VisA annotations (`image_anno.csv`) may list several defect types for one image (comma-separated), so the "
                  "number of distinct label strings exceeds the number of elementary anomaly types in the official README.", ""]
        L += ["| Category | Defect label: count |", "|---|---|"]
        for cat, c in a.items():
            L.append(f"| {cat} | " + "; ".join(f"{k}: {v}" for k, v in c["defect_types"].items()) + " |")
        L.append("")
        issues = [(cat, i) for cat, c in a.items() for i in c["issues"]]
        if issues:
            L += [f"## Integrity findings ({title})", ""]
            for cat, i in issues[:40]:
                L.append(f"- {cat}: {i}")
            if len(issues) > 40:
                L.append(f"- ... {len(issues) - 40} further findings in `outputs/results/dataset_audit.json`")
            L.append("")
    L += ["# 6. Fixed few-shot splits", "",
          f"Supports are drawn exclusively from the official training normals with K in {proto['shots']} and seeds "
          f"{proto['seeds']}. For each (dataset, category, seed) one permutation is drawn with "
          "`numpy.random.default_rng(seed * 1000003 + crc32(category))`; the K-shot support is its first K elements, so "
          "supports are nested (K=1 ⊂ K=2 ⊂ K=4 ⊂ K=8), which isolates the effect of K from sampling noise. The next "
          f"{proto['val_normal_size']} elements form a disjoint `val_normal` pool for model selection. Test images are "
          "never eligible; this is asserted during generation and re-checked by the test suite.", "",
          f"Generated files: {meta['n_split_files']} JSON files under `data/splits/<dataset>/k<K>/seed<seed>.json`, "
          "indexed with SHA-256 checksums in `data/splits/index.json`. Each file records the SHA-256 of the manifest it was "
          "derived from, so any silent change in the data invalidates the split.", ""]
    L += ["# 7. Observations relevant to method design", "",
          "- Defect size is highly skewed: the table columns *Median defect area* and *Defects < 1% area* quantify how many "
          "anomalies occupy less than 1% of the image. These tiny defects drive the resolution/patch-size trade-off "
          "for ViT backbones with 14-pixel patches and motivate the multi-resolution directions in the proposals report.",
          "- VisA images are larger and non-square, and several categories contain multiple instances "
          "(capsules, candle, macaroni1/2) or complex structure (pcb1-pcb4); MVTec AD images are square. A fixed "
          "aspect-preserving resize policy must be declared before any experiment.",
          "- MVTec AD contains object categories with free rotation or pose variation (e.g., screw, metal_nut) where "
          "a 1-4 image support cannot cover the pose distribution — a key motivation for pose-robust matching.",
          "- The `val_normal` pools are small (16 images) but sufficient to estimate the upper tail of nominal patch-score "
          "distributions for threshold calibration without touching test data.", ""]
    L += ["# 8. Reproduction", "", "`python scripts/prepare_datasets.py --auto-resume` (idempotent; resumes per category).", ""]
    return "\n".join(L)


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

    md = build_audit_markdown(audits, meta, ds_cfg, proto, mismatches, layout_stats)
    from fsiad.utils.atomic_io import atomic_write_text
    atomic_write_text(phase_src(0) / "00_dataset_audit.md", md)
    render_markdown(md, phase_dir(0) / "00_dataset_audit.docx", title="Dataset Audit Report",
                    subtitle="MVTec AD and VisA — inventory, organization, integrity checks, and fixed few-shot splits",
                    landscape=True, table_font=8)
    from fsiad.reporting.checklist import set_task

    n_issues = sum(len(c["issues"]) for a in audits.values() for c in a.values())
    ok = not mismatches["mvtec_ad"] and n_issues == 0
    st = "[DONE]" if ok else "[FAILED]"
    set_task("0.2", st, f"Manifests: MVTec AD {len(mv_rows)} images (15 categories), VisA {len(vi_rows)} images (12 categories); "
             "VisA exposed in MVTec layout with hard-linked images and binarized masks.",
             ["data/processed/manifests/", "data/processed/visa_mvtec_layout/"], render=False)
    set_task("0.3", st, f"Audit: {n_issues} integrity issues; MVTec AD reference-count mismatches: {len(mismatches['mvtec_ad'])}.",
             ["research/reports/phase0_data_foundation/00_dataset_audit.docx", "outputs/results/dataset_audit.json"],
             verification="tests/data/test_data_pipeline.py", render=False)
    set_task("0.4", st, f"{len(split_files)} nested split files with disjoint val_normal pools, bound to manifest SHA-256.",
             ["data/splits/"], verification="leak/nesting tests in tests/data/test_data_pipeline.py")
    log.info(f"dataset preparation finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
