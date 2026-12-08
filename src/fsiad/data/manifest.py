"""Unified dataset manifests for MVTec AD and VisA.

Every sample is described by one row with a common schema, so all downstream
code (splits, loaders, evaluation) is dataset-agnostic:

    dataset, category, split, label, defect_type, image, mask, group

* ``split``  in {train, test}  (official splits; VisA uses split_csv/1cls.csv)
* ``label``  0 = normal, 1 = anomalous
* ``image`` / ``mask`` are repository-relative POSIX paths ('' when no mask)
* ``group`` is the category family (texture/object for MVTec AD; VisA groups)
"""
from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

from ..utils.atomic_io import atomic_write_text
from ..utils.paths import PROJECT_ROOT, absolute

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Sample:
    dataset: str
    category: str
    split: str
    label: int
    defect_type: str
    image: str
    mask: str
    group: str


FIELDNAMES = [f.name for f in fields(Sample)]


def _rel(p: Path) -> str:
    return p.resolve().relative_to(PROJECT_ROOT).as_posix()


def _group_lookup(groups: dict[str, list[str]]) -> dict[str, str]:
    return {cat: g for g, cats in groups.items() for cat in cats}


def build_mvtec_manifest(raw_root: str | Path, groups: dict[str, list[str]], dataset: str = "mvtec_ad") -> list[Sample]:
    """MVTec-AD-style tree (also used for MPDD, which ships in the same layout)."""
    raw_root = absolute(raw_root)
    g = _group_lookup(groups)
    rows: list[Sample] = []
    for cat in sorted(g):
        cdir = raw_root / cat
        if not cdir.is_dir():
            raise FileNotFoundError(f"{dataset} category missing: {cdir}")
        for img in sorted((cdir / "train" / "good").iterdir()):
            if img.suffix.lower() in IMG_EXT:
                rows.append(Sample(dataset, cat, "train", 0, "good", _rel(img), "", g[cat]))
        for tdir in sorted((cdir / "test").iterdir()):
            if not tdir.is_dir():
                continue
            dtype = tdir.name
            for img in sorted(tdir.iterdir()):
                if img.suffix.lower() not in IMG_EXT:
                    continue
                if dtype == "good":
                    rows.append(Sample(dataset, cat, "test", 0, "good", _rel(img), "", g[cat]))
                else:
                    mask = cdir / "ground_truth" / dtype / f"{img.stem}_mask.png"
                    rows.append(Sample(dataset, cat, "test", 1, dtype, _rel(img), _rel(mask) if mask.exists() else "", g[cat]))
    return rows


def _visa_defect_types(raw_root: Path, cat: str) -> dict[str, str]:
    """Map image relpath -> defect description from <cat>/image_anno.csv."""
    out: dict[str, str] = {}
    with open(raw_root / cat / "image_anno.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["image"]] = r["label"].strip()
    return out


def build_visa_manifest(raw_root: str | Path, groups: dict[str, list[str]], split_csv: str = "split_csv/1cls.csv") -> list[Sample]:
    raw_root = absolute(raw_root)
    g = _group_lookup(groups)
    defect_maps = {cat: _visa_defect_types(raw_root, cat) for cat in g}
    rows: list[Sample] = []
    with open(raw_root / split_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cat = r["object"]
            label = 0 if r["label"] == "normal" else 1
            img = raw_root / r["image"]
            mask = raw_root / r["mask"] if r["mask"] else None
            dtype = "good" if label == 0 else defect_maps[cat].get(r["image"], "unknown")
            rows.append(
                Sample("visa", cat, r["split"], label, dtype, _rel(img), _rel(mask) if mask is not None else "", g[cat])
            )
    rows.sort(key=lambda s: (s.category, s.split, s.label, s.image))
    return rows


def write_manifest(rows: Iterable[Sample], path: str | Path) -> Path:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDNAMES, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(asdict(r))
    return atomic_write_text(absolute(path), buf.getvalue())


def read_manifest(path: str | Path) -> list[Sample]:
    with open(absolute(path), newline="", encoding="utf-8") as fh:
        return [Sample(**{**r, "label": int(r["label"])}) for r in csv.DictReader(fh)]
