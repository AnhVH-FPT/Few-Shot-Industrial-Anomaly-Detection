"""Dataset organization, manifests, audit consistency and few-shot split discipline."""
from __future__ import annotations

import os
from collections import defaultdict

import pytest

from fsiad.data.manifest import read_manifest
from fsiad.data.splits import file_sha256, load_split
from fsiad.utils.atomic_io import read_json
from fsiad.utils.config import load_config
from fsiad.utils.paths import CONFIG_DATA, MANIFESTS, PROJECT_ROOT, RESULTS, SPLITS, absolute, phase_dir

MAN = MANIFESTS
PROTO = load_config(CONFIG_DATA / "fewshot_protocol.yaml")
DS = load_config(CONFIG_DATA / "datasets.yaml")
DATASETS = ("mvtec_ad", "visa")

pytestmark = pytest.mark.skipif(not (MAN / "mvtec_ad.csv").exists(), reason="run scripts/prepare_datasets.py first")


@pytest.fixture(scope="module")
def manifests():
    return {d: read_manifest(MAN / f"{d}.csv") for d in DATASETS}


def test_category_coverage(manifests):
    assert len({r.category for r in manifests["mvtec_ad"]}) == 15
    assert len({r.category for r in manifests["visa"]}) == 12


def test_mvtec_counts_match_reference(manifests):
    cnt = defaultdict(lambda: [0, 0, 0])
    for r in manifests["mvtec_ad"]:
        cnt[r.category][0 if r.split == "train" else (1 if r.label == 0 else 2)] += 1
    for cat, ref in DS["mvtec_ad"]["reference_counts"].items():
        assert cnt[cat] == ref, cat


def test_visa_totals_match_reference(manifests):
    rows = manifests["visa"]
    assert sum(r.label == 0 for r in rows) == DS["visa"]["reference_totals"]["normal"]
    assert sum(r.label == 1 for r in rows) == DS["visa"]["reference_totals"]["anomalous"]


def test_visa_per_category_counts_match_official_readme(manifests):
    cnt = defaultdict(lambda: [0, 0])
    for r in manifests["visa"]:
        cnt[r.category][r.label] += 1
    for cat, (n_norm, n_anom, _n_types) in DS["visa"]["reference_counts"].items():
        assert cnt[cat] == [n_norm, n_anom], cat


def test_every_file_exists_and_anomalies_have_masks(manifests):
    for d, rows in manifests.items():
        for r in rows:
            assert absolute(r.image).exists(), r.image
            assert (r.label == 1) == bool(r.mask), r.image
            if r.mask:
                assert absolute(r.mask).exists(), r.mask
            assert r.split == "test" or r.label == 0, f"anomalous training image {r.image}"


def test_visa_mvtec_layout_uses_hardlinks_and_binary_masks(manifests):
    import numpy as np
    from PIL import Image

    root = PROJECT_ROOT / "data" / "processed" / "visa_mvtec_layout"
    sample = next(r for r in manifests["visa"] if r.label == 1)
    src = absolute(sample.image)
    dst = root / sample.category / "test" / "bad" / src.name
    assert dst.exists() and os.path.samefile(src, dst) or dst.stat().st_size == src.stat().st_size
    m = np.array(Image.open(root / sample.category / "ground_truth" / "bad" / f"{src.stem}_mask.png"))
    assert set(np.unique(m)) <= {0, 255} and m.max() == 255


@pytest.mark.parametrize("dataset", DATASETS)
def test_splits_complete_nested_disjoint_and_leak_free(manifests, dataset):
    rows = manifests[dataset]
    test_imgs = {r.image for r in rows if r.split == "test"}
    train_norm = defaultdict(set)
    for r in rows:
        if r.split == "train" and r.label == 0:
            train_norm[r.category].add(r.image)
    man_hash = file_sha256(MAN / f"{dataset}.csv")
    for seed in PROTO["seeds"]:
        prev = None
        for k in PROTO["shots"]:
            sp = load_split(dataset, k, seed)
            assert sp["manifest_sha256"] == man_hash, "split derived from a different manifest"
            assert set(sp["categories"]) == set(train_norm)
            for cat, c in sp["categories"].items():
                sup, val = c["support"], c["val_normal"]
                assert len(sup) == k and len(set(sup)) == k
                assert len(val) == PROTO["val_normal_size"]
                assert set(sup) <= train_norm[cat] and set(val) <= train_norm[cat]
                assert not (set(sup) | set(val)) & test_imgs, "TEST LEAKAGE"
                assert not set(sup) & set(val)
                if prev is not None:
                    assert prev[cat]["support"] == sup[: len(prev[cat]["support"])], "supports must be nested"
                    assert prev[cat]["val_normal"] == val
            prev = sp["categories"]


@pytest.mark.parametrize("dataset", DATASETS)
def test_seeds_produce_different_supports(dataset):
    sups = {seed: tuple(load_split(dataset, 8, seed)["categories"]["candle" if dataset == "visa" else "screw"]["support"])
            for seed in PROTO["seeds"]}
    assert len(set(sups.values())) == len(sups)


def test_split_index_checksums():
    idx = read_json(SPLITS / "index.json")
    assert len(idx["files"]) == 2 * len(PROTO["shots"]) * len(PROTO["seeds"])
    for rel, h in idx["files"].items():
        assert file_sha256(rel) == h, rel


def test_locked_test_set_refuses_without_ack():
    from fsiad.data.datasets import LockedTestSet

    with pytest.raises(PermissionError):
        LockedTestSet(str(MAN / "mvtec_ad.csv"), "screw")


def test_audit_report_and_json_exist():
    audit = read_json(RESULTS / "dataset_audit.json")
    assert not audit["mismatches"]["mvtec_ad"]
    for d in DATASETS:
        assert sum(len(c["issues"]) for c in audit["audits"][d].values()) == 0, d
    assert (phase_dir(0) / "00_dataset_audit.docx").stat().st_size > 10_000
