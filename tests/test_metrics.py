"""Step 2.1 gate: unified metric suite (core, P3 stratification, P4 calibration, statistics, profiler).

Dataset-compatibility tests read ground-truth masks of a few test images *only* with oracle or random
score maps (format checks, no model output, no selection) — permitted by the study protocol rule 8.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from fsiad.metrics import (SIZE_BINS, compute_pixel_stats, evaluate_category, image_metrics, patch_map_to_pixels,
                           pixel_auroc_from_stats, size_bin_of, stratified_image_auroc, stratified_pixel_metrics,
                           write_metrics_json)
from fsiad.metrics.calibration import (crc_false_alarm_threshold, far_spread, normalize, realized_far,
                                       robust_normalizer, spatial_blocks, split_conformal_threshold)
from fsiad.metrics.core import STRUCT_8, aupro_from_stats, integrate_to_limit
from fsiad.metrics.stats import holm_bonferroni, rank_biserial, test_family, wilcoxon_paired
from fsiad.utils.atomic_io import read_json
from fsiad.utils.paths import MANIFESTS, absolute

RNG = np.random.default_rng(0)


# ------------------------------------------------------------------------------- core
def test_image_metrics_against_sklearn():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    m = image_metrics(y, s)
    assert m["image_auroc"] == pytest.approx(0.75)
    assert m["image_auroc"] == pytest.approx(roc_auc_score(y, s))
    with pytest.raises(ValueError):
        image_metrics([0, 0], [0.1, 0.2])


def _random_masks(n=6, shape=(40, 50), rng=RNG):
    masks = []
    for i in range(n):
        m = np.zeros(shape, bool)
        if i % 2:  # anomalous images get 1-3 rectangles
            for _ in range(rng.integers(1, 4)):
                y, x = rng.integers(0, shape[0] - 8), rng.integers(0, shape[1] - 8)
                m[y:y + rng.integers(2, 8), x:x + rng.integers(2, 8)] = True
        masks.append(m)
    return masks


def test_histogram_pixel_auroc_matches_sklearn():
    masks = _random_masks()
    maps = [m * 0.6 + RNG.random(m.shape) for m in masks]
    st = compute_pixel_stats(masks, maps)
    exact = roc_auc_score(np.concatenate([m.ravel() for m in masks]), np.concatenate([s.ravel() for s in maps]))
    assert abs(pixel_auroc_from_stats(st) - exact) < 1e-3


def _exact_aupro(masks, maps, limit=0.3):
    """Brute-force reference: one threshold per unique score value."""
    regions = []
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m, structure=STRUCT_8)
        regions += [(i, lab == k) for k in range(1, n + 1)]
    allv = np.concatenate([s.ravel() for s in maps])
    neg = np.concatenate([s[~m] for s, m in zip(maps, masks)])
    fpr, pro = [0.0], [0.0]
    for t in np.unique(allv)[::-1]:
        fpr.append(np.mean(neg >= t))
        pro.append(np.mean([np.mean(maps[i][r] >= t) for i, r in regions]))
    return integrate_to_limit(np.array(fpr), np.array(pro), limit) / limit


def test_histogram_aupro_equals_exact_on_quantized_scores():
    masks = _random_masks(8)
    n_bins = 64
    maps = [np.clip(np.round(m * 20 + RNG.normal(20, 12, m.shape)), 0, n_bins - 1) for m in masks]
    maps[0][0, 0], maps[0][0, 1] = 0, n_bins - 1  # pin the range so each integer maps to its own bin
    st = compute_pixel_stats(masks, maps, n_bins=n_bins)
    assert aupro_from_stats(st) == pytest.approx(_exact_aupro(masks, maps), abs=1e-9)


def test_aupro_sanity_perfect_and_random():
    masks = _random_masks(8)
    perfect = [m + 1e-3 * RNG.random(m.shape) for m in masks]
    rand = [RNG.random(m.shape) for m in masks]
    assert aupro_from_stats(compute_pixel_stats(masks, perfect)) > 0.99
    assert aupro_from_stats(compute_pixel_stats(masks, rand)) < 0.3


# ------------------------------------------------------------------------------- P3
def test_size_bins_and_stratified_pixel_metrics():
    shape = (100, 100)  # 10,000 px: 0.1% = 10 px, 1% = 100 px
    m1 = np.zeros(shape, bool); m1[5:8, 5:8] = True       # 9 px  -> <0.1%
    m2 = np.zeros(shape, bool); m2[40:45, 40:50] = True   # 50 px -> 0.1-1%
    m3 = np.zeros(shape, bool); m3[60:80, 60:80] = True   # 400 px -> >1%
    normal = np.zeros(shape, bool)
    masks = [m1, m2, m3, normal]
    maps = [RNG.random(shape) * 0.5 for _ in masks]
    maps[0][m1] += 1.0  # only the tiny defect is detected perfectly
    st = compute_pixel_stats(masks, maps)
    assert [size_bin_of(f) for f in st.region_frac] == ["<0.1%", "0.1-1%", ">1%"]
    res = stratified_pixel_metrics(st)
    assert {k: v["n_regions"] for k, v in res.items()} == {"<0.1%": 1, "0.1-1%": 1, ">1%": 1}
    assert res["<0.1%"]["aupro"] > 0.95 and res["<0.1%"]["pixel_auroc"] > 0.99
    assert res[">1%"]["pixel_auroc"] < 0.7
    assert [b[0] for b in SIZE_BINS] == ["<0.1%", "0.1-1%", ">1%"]


def test_stratified_image_auroc_and_evaluate_bundle(tmp_path):
    masks = _random_masks(10)
    labels = [int(m.any()) for m in masks]
    maps = [m * 1.0 + 0.01 * RNG.random(m.shape) for m in masks]
    scores = [float(np.max(s)) for s in maps]
    types = ["good" if lab == 0 else ("rot" if i % 4 == 1 else "scratch") for i, lab in enumerate(labels)]
    out = evaluate_category(labels, scores, masks, maps, defect_types=types)
    assert out["image_auroc"] == 1.0 and out["aupro"] > 0.99
    assert set(out["defect_type_auroc"]) == {"rot", "scratch"}
    strat = stratified_image_auroc(labels, scores, [m.mean() for m in masks])
    assert sum(v["n_anomalous"] for v in strat.values()) == sum(labels)
    p = write_metrics_json(tmp_path / "metrics.json", method="unit", dataset="toy", category="c", k=1, seed=42,
                           config={"a": 1}, metrics=out)
    d = read_json(p)
    assert d["schema_version"] == 1 and d["metrics"]["n_images"] == 10 and len(d["config_hash"]) == 16


def test_patch_map_to_pixels_shape_and_smoothing():
    grid = np.zeros((4, 6), np.float32); grid[1, 2] = 1.0
    out = patch_map_to_pixels(grid, (56, 84))
    assert out.shape == (56, 84) and out.max() < 1.0 and out.max() > 0


# ------------------------------------------------------------------------------- P4
def test_split_conformal_feasibility_and_coverage():
    assert split_conformal_threshold(np.arange(4), 0.1) == (float("inf"), False)   # ceil(5*0.9)=5 > 4
    thr, ok = split_conformal_threshold(np.arange(19), 0.1)
    assert ok and thr == 17.0                                                         # 18th smallest
    rng = np.random.default_rng(1)
    fars = []
    for _ in range(2000):
        cal, test = rng.normal(size=19), rng.normal(size=200)
        fars.append(realized_far(test, split_conformal_threshold(cal, 0.1)[0]))
    assert np.mean(fars) <= 0.1 + 0.01


def test_crc_false_alarm_area_guarantee_and_infeasibility():
    assert crc_false_alarm_threshold([np.zeros((4, 4))] * 3, alpha=0.1)[1] is False  # 1/4 > 0.1
    rng = np.random.default_rng(2)
    areas = []
    for _ in range(300):
        cal = [rng.gamma(2.0, size=(16, 16)) for _ in range(19)]
        lam, ok = crc_false_alarm_threshold(cal, alpha=0.1)
        assert ok
        areas.append(np.mean(rng.gamma(2.0, size=(16, 16)) > lam))
    assert np.mean(areas) <= 0.1 + 0.01


def test_normalization_reduces_cross_category_far_spread():
    rng = np.random.default_rng(3)
    scales = {"a": (0.1, 0.02), "b": (0.5, 0.1), "c": (2.0, 0.5)}
    raw_cal, norm_cal, stats = [], [], {}
    for c, (mu, sd) in scales.items():
        ref = rng.normal(mu, sd, 50)
        stats[c] = robust_normalizer(ref)
        raw_cal += list(ref)
        norm_cal += list(normalize(ref, *stats[c]))
    thr_raw, _ = split_conformal_threshold(raw_cal, 0.1)
    thr_norm, _ = split_conformal_threshold(norm_cal, 0.1)
    far_raw, far_norm = {}, {}
    for c, (mu, sd) in scales.items():
        test = rng.normal(mu, sd, 2000)
        far_raw[c] = realized_far(test, thr_raw)
        far_norm[c] = realized_far(normalize(test, *stats[c]), thr_norm)
    # sanity check on simulated data (not a pre-registered claim): at least a two-fold spread reduction
    assert far_spread(far_norm)["std"] < 0.5 * far_spread(far_raw)["std"]


def test_spatial_blocks_partition():
    m = np.arange(35).reshape(5, 7)
    blocks = spatial_blocks(m, (2, 2))
    assert len(blocks) == 4 and sum(b.size for b in blocks) == m.size


# ------------------------------------------------------------------------------- statistics
def test_wilcoxon_matches_scipy_and_effect_sizes():
    a = np.array([0.91, 0.88, 0.95, 0.80, 0.85, 0.90, 0.93, 0.87, 0.92, 0.89])
    b = a - np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.04, 0.0, 0.01, 0.02, 0.03])
    r = wilcoxon_paired(a, b)
    ref = sps.wilcoxon(a, b, zero_method="pratt", alternative="two-sided")
    assert r["p_value"] == pytest.approx(ref.pvalue) and r["statistic"] == pytest.approx(ref.statistic)
    assert r["ci95_median_diff"][0] <= r["median_diff"] <= r["ci95_median_diff"][1]
    assert rank_biserial([1, 2, 3]) == 1.0 and rank_biserial([-1, -2]) == -1.0
    assert wilcoxon_paired([1, 2], [1, 2])["p_value"] == 1.0


def test_holm_bonferroni_textbook_example():
    adj, rej = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert rej == [True, False, False, True]
    fam = test_family({"k1": (np.arange(10) + 1.0, np.arange(10)), "k2": (np.arange(10), np.arange(10))})
    assert fam["tests"]["k1"]["p_holm"] >= fam["tests"]["k1"]["p_value"]


# ------------------------------------------------------------------------------- profiler
def test_profiler_cpu_and_cuda():
    torch = pytest.importorskip("torch")
    from fsiad.metrics.profiler import profile_callable

    x = torch.randn(64, 64)
    cpu = profile_callable(lambda t: t @ t, [x], warmup=2, repeats=5, device="cpu")
    assert cpu["device"] == "cpu" and cpu["latency_ms"]["mean"] > 0 and cpu["peak_vram_allocated_mb"] is None
    if torch.cuda.is_available():
        xg = torch.randn(512, 512, device="cuda")
        g = profile_callable(lambda t: t @ t, [xg], warmup=3, repeats=10, device="cuda")
        assert g["device"] == "cuda" and g["peak_vram_allocated_mb"] > 0 and g["images_per_second"] > 0
        assert "gpu" in g["environment"]


# ------------------------------------------------------------------------------- backward compatibility
def test_legacy_import_path_still_works():
    from fsiad.evaluation.metrics import aupro, image_metrics as im2, pixel_auroc  # noqa: F401

    assert im2([0, 1], [0.0, 1.0])["image_auroc"] == 1.0


MAN = MANIFESTS


@pytest.mark.skipif(not (MAN / "visa.csv").exists(), reason="datasets not prepared")
@pytest.mark.parametrize("dataset,category,expect_no_large", [("mvtec_ad", "screw", False), ("visa", "macaroni1", True),
                                                              ("visa", "candle", False)])
def test_real_mask_formats_native_resolution(dataset, category, expect_no_large):
    from fsiad.data.datasets import _load_mask
    from fsiad.data.manifest import read_manifest
    from PIL import Image

    rows = [r for r in read_manifest(MAN / f"{dataset}.csv") if r.category == category and r.split == "test"]
    sel = [r for r in rows if r.label == 1][:4] + [r for r in rows if r.label == 0][:3]
    masks = []
    for r in sel:
        with Image.open(absolute(r.image)) as im:
            masks.append(_load_mask(r.mask, im.size).astype(bool))
    assert all(m.dtype == bool and m.ndim == 2 for m in masks)
    labels = [r.label for r in sel]
    oracle = [m.astype(np.float32) + 0.01 * RNG.random(m.shape, dtype=np.float32) for m in masks]
    res = evaluate_category(labels, [float(o.max()) for o in oracle], masks, oracle,
                            defect_types=[r.defect_type for r in sel])
    assert res["image_auroc"] == 1.0 and res["pixel_auroc"] > 0.999 and res["aupro"] > 0.99
    assert res["n_regions"] >= 4
    if expect_no_large:  # audit: every macaroni1 anomaly is below 1% of the image area
        assert res["p3_pixel_by_region_size"][">1%"]["n_regions"] == 0
    rand = [RNG.random(m.shape, dtype=np.float32) for m in masks]
    st = compute_pixel_stats(masks, rand)
    assert 0.45 < pixel_auroc_from_stats(st) < 0.55


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA not available")
def test_gpu_pixel_stats_identical_to_cpu_reference():
    """P2-7: the CUDA accumulator must reproduce the validated CPU statistics bit for bit."""
    from fsiad.metrics.core import compute_pixel_stats
    rng = np.random.default_rng(7)
    masks, maps = [], []
    for i in range(12):
        h, w = (60, 80) if i % 3 else (45, 70)
        m = np.zeros((h, w), np.uint8)
        if i % 2:
            m[5:15, 10:30] = 1
            m[30:33, 50:52] = 1
        masks.append(m)
        maps.append(rng.random((h, w)).astype(np.float32) * (1 + i))
    a = compute_pixel_stats(masks, maps, n_bins=512, device="cpu")
    g = compute_pixel_stats(masks, maps, n_bins=512, device="cuda")
    assert np.array_equal(a.neg_hist, g.neg_hist) and np.array_equal(a.region_hist, g.region_hist)
    assert np.array_equal(a.region_area, g.region_area) and a.image_defect_frac == g.image_defect_frac
