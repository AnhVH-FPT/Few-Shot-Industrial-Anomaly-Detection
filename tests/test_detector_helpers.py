"""Helper functions of the detectors, and the rule that only the evaluation package opens the test images."""
from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from fsiad.detectors.base import mean_top1p, nn_min_cosine_distance, nn_min_l2_distance
from fsiad.utils.paths import PROJECT_ROOT


def test_mean_top1p_matches_official_definition():
    v = np.arange(1000, dtype=float)
    assert mean_top1p(v) == pytest.approx(np.mean(np.arange(990, 1000)))
    assert mean_top1p(np.array([0.1, 0.7, 0.3])) == pytest.approx(0.7)


def test_nearest_neighbour_distances_match_brute_force():
    g = torch.Generator().manual_seed(0)
    q, m = torch.randn(300, 16, generator=g), torch.randn(500, 16, generator=g)
    qn, mn = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(m, dim=1)
    ref_cos = 1 - (qn @ mn.T).max(1).values
    assert torch.allclose(nn_min_cosine_distance(qn, mn, chunk=64), ref_cos, atol=1e-6)
    ref_l2 = torch.cdist(q, m).min(1).values
    assert torch.allclose(nn_min_l2_distance(q, m, chunk=64), ref_l2, atol=1e-4)


def test_only_the_evaluation_package_opens_the_locked_test_set():
    """LockedTestSet(..., i_am_final_evaluation=True) may appear only in fsiad.evaluation."""
    offenders = []
    for p in list((PROJECT_ROOT / "src").rglob("*.py")) + list((PROJECT_ROOT / "scripts").rglob("*.py")):
        if re.search(r"i_am_final_evaluation\s*=\s*True", p.read_text(encoding="utf-8")):
            if "src/fsiad/evaluation/" not in p.as_posix() and not p.as_posix().endswith("src/fsiad/data/datasets.py"):
                offenders.append(p.relative_to(PROJECT_ROOT).as_posix())
    assert offenders == []
    for pkg in ("detectors", "thresholds", "backbones"):
        for p in (PROJECT_ROOT / "src" / "fsiad" / pkg).rglob("*.py"):
            assert "LockedTestSet" not in p.read_text(encoding="utf-8"), p
