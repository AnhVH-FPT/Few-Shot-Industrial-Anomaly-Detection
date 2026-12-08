"""DPLM-AD re-implementation: component tests on synthetic data (no dataset images, no backbone)."""
import numpy as np
import torch
import torch.nn.functional as F

from fsiad.baselines.dplm_ad import oas, probe_images, spherical_kmeans


def test_probes():
    p = probe_images(64)
    assert len(p) == 12 and all(x.shape == (64, 64, 3) and x.dtype == np.uint8 for x in p)
    assert len({x.tobytes() for x in p}) == 12


def test_kmeans_min_cluster_size_and_determinism():
    g = torch.Generator().manual_seed(0)
    X = F.normalize(torch.randn(300, 8, generator=g), dim=-1)
    a = spherical_kmeans(X, 12, seed=3)
    b = spherical_kmeans(X, 12, seed=3)
    assert torch.equal(a, b)
    assert torch.bincount(a).min() >= 5


def test_oas_is_shrunk_and_psd():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(20, 10, generator=g, dtype=torch.float64)
    S = torch.cov(X.T)
    Sh = oas(S, 20)
    assert torch.allclose(torch.trace(Sh), torch.trace(S))
    assert torch.linalg.eigvalsh(Sh).min() > 0
