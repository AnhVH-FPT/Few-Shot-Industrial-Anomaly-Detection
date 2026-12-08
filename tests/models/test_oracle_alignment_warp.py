"""The known-pose warp of the oracle-alignment experiment (accepted proposal P3-3) must return the exact token-unit
transform from the warped grid back to the original grid. Synthetic images only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
from p3_oracle_alignment import known_warp  # noqa: E402

from fsiad.models import geometry as geo  # noqa: E402


def _centroid_token(img: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(img[..., 0] > 128)
    return np.array([(xs.mean() - 6.5) / 14.0, (ys.mean() - 6.5) / 14.0])


def test_known_warp_maps_back_to_original_token():
    rng = np.random.default_rng(0)
    for _ in range(5):
        img = np.zeros((448, 448, 3), np.uint8)
        tx, ty = rng.integers(10, 22, 2)
        img[14 * ty:14 * ty + 14, 14 * tx:14 * tx + 14] = 255
        warped, T = known_warp(img, rng)
        back = geo.apply(T, _centroid_token(warped)[None])[0]
        assert np.allclose(back, [tx, ty], atol=0.15), (back, tx, ty)


def test_known_warp_is_rigid():
    _, T = known_warp(np.zeros((448, 448, 3), np.uint8), np.random.default_rng(1))
    assert abs(geo.scale_of(T) - 1.0) < 1e-9
    assert 5.0 - 1e-6 <= abs(np.rad2deg(geo.angle_of(T))) <= 25.0 + 1e-6
