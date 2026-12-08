"""End-to-end dry run of the H6 analysis (plan v6, Section 12) on synthetic scores; no image and no real score is read."""
from __future__ import annotations

import logging
import sys

import numpy as np
import pytest

from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.paths import PROJECT_ROOT

sys.path[:0] = [str(p) for p in (PROJECT_ROOT / "scripts").iterdir() if p.is_dir()]


@pytest.fixture
def h6(tmp_path, monkeypatch):
    import run_h6 as m

    cats = [f"c{i}" for i in range(8)]
    sizes = {"primary_normal": 400, "lighting_shift_normal": 30, "primary_anomalous": 20}
    sets = {c: {n: [f"{c}/{n}/{i}" for i in range(s)] for n, s in sizes.items()} for c in cats}
    sets["c7"]["lighting_shift_normal"] = []                                     # a category without shifted images
    z = {a: float(np.quantile(np.random.default_rng(9).normal(size=200_000), 1 - a)) for a in m.ALPHAS}
    thr = {f"{src}|a{a}|k{k}|s{s}": {"raw": 1.0 + 0.1 * z[a] - (0.3 if src == "visa" else 0.0), "norm": z[a]}
           for src in m.SOURCES for a in m.ALPHAS for k in m.SHOTS for s in m.SEEDS}
    atomic_write_json(tmp_path / "sets.json", {"categories": sets})
    atomic_write_json(tmp_path / "thr.json", {"thresholds": thr})
    path = lambda k, s, c: tmp_path / "units" / f"{k}_{s}_{c}.json"  # noqa: E731
    for k in m.SHOTS:
        for s in m.SEEDS:
            for i, c in enumerate(cats):
                rng = np.random.default_rng([k, s, i])
                mu, sd = 1.0 + 0.01 * i, 0.1
                n = {name: (rng.normal(mu + (1.0 if name == "primary_anomalous" else 0.0), sd, len(v))).tolist() for name, v in sets[c].items()}
                atomic_write_json(path(k, s, c), {"image_normalizer": [mu, sd], "image_scores_raw": n})
    monkeypatch.setattr(m, "H6", tmp_path)
    monkeypatch.setattr(m, "IMAGE_SETS", str(tmp_path / "sets.json"))
    monkeypatch.setattr(m, "THRESHOLDS", str(tmp_path / "thr.json"))
    monkeypatch.setattr(m, "unit_path", path)
    monkeypatch.setattr(m, "verify_inputs", lambda: {"files": {}})
    return m


def test_analysis_recovers_a_calibrated_normalized_threshold(h6, tmp_path):
    h6.analyze(logging.getLogger("t"))
    r = read_json(tmp_path / "h6_results.json")
    assert r["supported"] and r["criterion_A"] and r["criterion_B"]
    for a in h6.ALPHAS:
        assert abs(r["criterion_B_levels"][f"visa|a{a}"]["norm"]["mean_far"] - a) < 0.02
        assert r["criterion_B_levels"][f"visa|a{a}"]["raw"]["mean_far"] > 2 * a          # shifted raw threshold is too loose
    sec = r["secondary_descriptive"]
    assert sec["image_auroc_by_k"]["1"]["mean"] > 0.99
    assert sec["detection_rate_primary_anomalous"]["visa|a0.1|norm"]["mean"] > 0.99
    assert "c7" not in sec["far_lighting_shift_normal"]["visa|a0.1|norm"]["per_category"]
    with pytest.raises(SystemExit):
        h6.analyze(logging.getLogger("t"))                                       # the verdict cannot be overwritten


def test_analysis_refuses_incomplete_units(h6, tmp_path):
    h6.unit_path(1, 42, "c0").unlink()
    with pytest.raises(SystemExit):
        h6.analyze(logging.getLogger("t"))
