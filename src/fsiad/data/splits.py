"""Fixed few-shot support splits shared by every method.

For each (dataset, category, seed) a single permutation of the official
*training normals* is drawn with ``numpy.random.default_rng(seed + crc32(category))``.
* support(K) = first K items of the permutation  -> nested: K=1 ⊂ 2 ⊂ 4 ⊂ 8
* val_normal = the next ``val_normal_size`` items -> disjoint from every support
Test images are never eligible; this is asserted at generation time and in tests.
"""
from __future__ import annotations

import hashlib
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..utils.atomic_io import atomic_write_json, read_json
from ..utils.paths import SPLITS, absolute
from .manifest import Sample


def _category_seed(seed: int, category: str) -> int:
    return (int(seed) * 1_000_003 + zlib.crc32(category.encode("utf-8"))) % (2**32)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(absolute(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_category_split(train_normals: list[str], seed: int, category: str, shots: list[int], val_size: int) -> dict:
    pool = sorted(train_normals)
    kmax = max(shots)
    if len(pool) < kmax + val_size:
        raise ValueError(f"{category}: only {len(pool)} train normals, need {kmax + val_size}")
    rng = np.random.default_rng(_category_seed(seed, category))
    perm = [pool[i] for i in rng.permutation(len(pool))]
    return {
        "support": {str(k): perm[:k] for k in shots},
        "val_normal": perm[kmax : kmax + val_size],
    }


def generate_splits(
    dataset: str,
    rows: list[Sample],
    shots: list[int],
    seeds: list[int],
    val_size: int,
    out_dir: str | Path,
    manifest_path: str | Path,
    resume: bool = True,
) -> list[Path]:
    """Write ``<out_dir>/<dataset>/k<K>/seed<seed>.json`` (all categories per file)."""
    out_dir = absolute(out_dir)
    test_images = {r.image for r in rows if r.split == "test"}
    train_normals: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r.split == "train" and r.label == 0:
            train_normals[r.category].append(r.image)
    manifest_hash = file_sha256(manifest_path)
    written: list[Path] = []
    for seed in seeds:
        per_cat = {c: make_category_split(v, seed, c, shots, val_size) for c, v in sorted(train_normals.items())}
        for cat, sp in per_cat.items():
            leaked = (set(sp["val_normal"]) | set(sp["support"][str(max(shots))])) & test_images
            assert not leaked, f"test leakage in split {dataset}/{cat}/seed{seed}: {leaked}"
        for k in shots:
            path = out_dir / dataset / f"k{k}" / f"seed{seed}.json"
            payload = {
                "dataset": dataset,
                "k": k,
                "seed": seed,
                "protocol": "nested supports from official train normals; val_normal disjoint; test locked",
                "manifest": Path(manifest_path).as_posix(),
                "manifest_sha256": manifest_hash,
                "categories": {c: {"support": sp["support"][str(k)], "val_normal": sp["val_normal"]} for c, sp in per_cat.items()},
            }
            existing = read_json(path) if resume else None
            if existing is not None and existing == payload:
                written.append(path)
                continue
            atomic_write_json(path, payload)
            written.append(path)
    return written


def load_split(dataset: str, k: int, seed: int, splits_dir: str | Path = SPLITS) -> dict:
    return read_json(absolute(splits_dir) / dataset / f"k{k}" / f"seed{seed}.json")
