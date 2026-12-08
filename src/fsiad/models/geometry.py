"""Similarity transforms on token-grid coordinates (frozen plan Section 2.3, steps 3-4).

Coordinates are (x, y) = (column, row) in token units. A similarity is stored as a 3 x 3 homogeneous matrix
T = [[s cos a, -s sin a, tx], [s sin a, s cos a, ty], [0, 0, 1]] mapping source points to destination points.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def similarity_matrix(scale: float, angle_rad: float, tx: float, ty: float) -> np.ndarray:
    c, s = scale * np.cos(angle_rad), scale * np.sin(angle_rad)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pts: (N, 2) -> (N, 2)."""
    return pts @ T[:2, :2].T + T[:2, 2]


def scale_of(T: np.ndarray) -> float:
    return float(np.hypot(T[0, 0], T[1, 0]))


def angle_of(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (Umeyama 1991) mapping src -> dst; src, dst: (N, 2), N >= 2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / len(src)
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    t = mu_d - scale * R @ mu_s
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = scale * R, t
    return T


@dataclass
class RansacResult:
    T: np.ndarray | None
    inliers: np.ndarray            # boolean (N,)
    n_inliers: int
    confidence: float              # rho = inliers / correspondences
    iterations: int


def ransac_similarity(src: np.ndarray, dst: np.ndarray, threshold: float = 1.5, confidence: float = 0.999,
                      max_iters: int = 2000, scale_range: tuple[float, float] = (0.8, 1.25),
                      rng: np.random.Generator | None = None, chunk: int = 128) -> RansacResult:
    """Plan Section 2.3 step 3: 2-point minimal samples, inlier threshold in token units, adaptive iteration count
    targeting ``confidence`` (capped at ``max_iters``), scale constrained to ``scale_range``, Umeyama refit on all
    inliers (the refit is accepted only if its scale also lies in range).

    Hypotheses are drawn and scored in vectorized chunks; the adaptive stopping rule is applied in sample order,
    so the result equals that of the sequential loop over the same sample sequence."""
    n = len(src)
    rng = rng if rng is not None else np.random.default_rng(0)
    if n < 2:
        return RansacResult(None, np.zeros(n, bool), 0, 0.0, 0)
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    best_cnt, best_k, best_a, best_b, it, needed = -1, -1, None, None, 0, max_iters
    while it < min(needed, max_iters):
        m = min(chunk, max_iters - it)
        i = rng.integers(0, n, m)
        j = rng.integers(0, n - 1, m)
        j = j + (j >= i)
        den = zs[j] - zs[i]
        ok = np.abs(den) > 1e-9
        a = np.where(ok, (zd[j] - zd[i]) / np.where(ok, den, 1), 0)
        b = zd[i] - a * zs[i]
        sc = np.abs(a)
        ok &= (sc >= scale_range[0]) & (sc <= scale_range[1])
        err = np.abs(a[:, None] * zs[None, :] + b[:, None] - zd[None, :])
        cnt = np.where(ok, (err <= threshold).sum(1), -1)
        for q in range(m):                       # sequential adaptive rule over this chunk
            it += 1
            if cnt[q] > best_cnt:
                best_cnt, best_a, best_b = int(cnt[q]), a[q], b[q]
                w = best_cnt / n
                if w >= 1.0:
                    needed = it
                elif w > 0:
                    needed = int(np.ceil(np.log(1 - confidence) / np.log(max(1e-12, 1 - w * w))))
            if it >= needed:
                break
    if best_a is None or best_cnt < 2:
        return RansacResult(None, np.zeros(n, bool), 0, 0.0, it)
    best_inl = np.abs(best_a * zs + best_b - zd) <= threshold
    T = umeyama(src[best_inl], dst[best_inl])
    if not (scale_range[0] <= scale_of(T) <= scale_range[1]):
        return RansacResult(None, best_inl, best_cnt, best_cnt / n, it)
    inl = np.linalg.norm(apply(T, src) - dst, axis=1) <= threshold
    if inl.sum() >= best_cnt:
        best_inl, best_cnt = inl, int(inl.sum())
    return RansacResult(T, best_inl, best_cnt, best_cnt / n, it)


def rotation_about_center(angle_deg: float, center_xy: tuple[float, float]) -> np.ndarray:
    """Matrix of a counter-clockwise image rotation (cv2.getRotationMatrix2D convention) in (x, y) coordinates."""
    a = np.deg2rad(angle_deg)
    cx, cy = center_xy
    # cv2 rotates by +angle counter-clockwise on screen, i.e. clockwise in (x right, y down) math sense
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    T = np.eye(3)
    T[:2, :2] = R
    T[:2, 2] = np.array([cx, cy]) - R @ np.array([cx, cy])
    return T
