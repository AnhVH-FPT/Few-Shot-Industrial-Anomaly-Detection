"""Synthetic proxy v2.0 (plan amendment v3, Section 9.2; accepted proposal P2-9).

Proxy v1.1 geometric anomalies (30-80% displacement, 30-180 degree rotation) were detected almost perfectly by every
baseline, so the proxy could not see the geometric effect the proposed method targets. v2.0 keeps the v1.1
non-geometric types and foreground, and replaces the geometric types by finer, pose-realistic ones:

* ``displacement``: a square component region is shifted by 5-20% of its side (in-painted source).
* ``rotation``: a disk around a foreground point is rotated in place by 5-25 degrees (either direction).
* ``part_pose``: a component region (15-30% of the foreground bounding box side) receives a small rigid motion
  (rotation 3-15 degrees and translation 2-8% of the bounding box side); the vacated area is in-painted.

All geometric magnitude ranges are multiplied by one pre-declared ``scale`` (1.0 at the first attempt). The
amendment allows at most two adjustments of this single factor, each logged; ``scale`` is part of the seed key and of
every recipe, so each attempt is a distinct, reproducible proxy. The v1.1 generator is untouched.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from .generator import (MAX_TRIES, MIN_MEAN_CHANGE, _blob, _cutpaste, _inpaint, _mean_change, _sample_center)

GENERATOR_VERSION = "2.0"
GEOMETRIC = ("displacement", "rotation", "part_pose")
NON_GEOMETRIC = ("cutpaste", "blob")
TYPES = GEOMETRIC + NON_GEOMETRIC


def generator_seed(dataset: str, category: str, seed: int, index: int, kind: str, scale: float) -> int:
    key = f"fsiad-synthetic-v{GENERATOR_VERSION}|scale={scale:.4f}|{dataset}|{category}|{seed}|{index}|{kind}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def _displacement(img, fg, rng, scale):
    h, w = fg.shape
    a = int(round(rng.uniform(0.10, 0.25) * min(h, w)))
    cy, cx = _sample_center(fg, a // 2 + 1, rng)
    y0, x0 = int(np.clip(cy - a // 2, 0, h - a)), int(np.clip(cx - a // 2, 0, w - a))
    ang = rng.uniform(0, 2 * np.pi)
    dist = max(1.0, rng.uniform(0.05, 0.20) * scale * a)
    y1 = int(np.clip(round(y0 + dist * np.sin(ang)), 0, h - a))
    x1 = int(np.clip(round(x0 + dist * np.cos(ang)), 0, w - a))
    patch = img[y0:y0 + a, x0:x0 + a].copy()
    src = np.zeros((h, w), np.uint8)
    src[y0:y0 + a, x0:x0 + a] = 1
    out = _inpaint(img, src)
    out[y1:y1 + a, x1:x1 + a] = patch
    mask = src.copy()
    mask[y1:y1 + a, x1:x1 + a] = 1
    return out, mask, {"side": a, "src_yx": [y0, x0], "dst_yx": [y1, x1], "shift_px": float(dist)}


def _rotation(img, fg, rng, scale):
    h, w = fg.shape
    r = int(round(rng.uniform(0.08, 0.18) * min(h, w)))
    cy, cx = _sample_center(fg, r + 1, rng)
    angle = float(min(180.0, rng.uniform(5, 25) * scale) * (1 if rng.random() < 0.5 else -1))
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (cx, cy), r, 1, -1)
    out = img.copy()
    out[mask > 0] = rot[mask > 0]
    return out, mask, {"radius": r, "center_yx": [cy, cx], "angle_deg": angle}


def _part_pose(img, fg, rng, scale):
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    if len(ys) == 0:
        ys, xs = np.array([0, h - 1]), np.array([0, w - 1])
    bside = max(16, min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
    a = int(np.clip(round(rng.uniform(0.15, 0.30) * bside), 8, min(h, w) - 2))
    cy, cx = _sample_center(fg, a // 2 + 1, rng)
    y0, x0 = int(np.clip(cy - a // 2, 0, h - a)), int(np.clip(cx - a // 2, 0, w - a))
    region = np.zeros((h, w), np.uint8)
    region[y0:y0 + a, x0:x0 + a] = 1
    region &= fg.astype(np.uint8) if fg[y0:y0 + a, x0:x0 + a].mean() > 0.3 else region
    angle = float(rng.uniform(3, 15) * scale * (1 if rng.random() < 0.5 else -1))
    t = rng.uniform(0.02, 0.08) * scale * bside
    ang = rng.uniform(0, 2 * np.pi)
    M = cv2.getRotationMatrix2D((float(x0 + a / 2), float(y0 + a / 2)), angle, 1.0)
    M[0, 2] += t * np.cos(ang)
    M[1, 2] += t * np.sin(ang)
    moved_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    moved = cv2.warpAffine(region, M, (w, h), flags=cv2.INTER_NEAREST)
    out = _inpaint(img, region)
    out[moved > 0] = moved_img[moved > 0]
    mask = ((region > 0) | (moved > 0)).astype(np.uint8)
    return out, mask, {"side": a, "box_side": bside, "angle_deg": angle, "shift_px": float(t), "src_yx": [y0, x0]}


def _cp(img, fg, rng, scale):
    return _cutpaste(img, fg, rng)


def _bl(img, fg, rng, scale):
    return _blob(img, fg, rng)


_FUNCS = {"displacement": _displacement, "rotation": _rotation, "part_pose": _part_pose, "cutpaste": _cp, "blob": _bl}


def synthesize(img: np.ndarray, kind: str, gen_seed: int, fg: tuple[np.ndarray, bool], scale: float = 1.0):
    """Same contract and acceptance rule as the v1.1 generator, with the v2.0 geometric types."""
    if kind not in _FUNCS:
        raise ValueError(kind)
    rng = np.random.default_rng(gen_seed)
    fgm, reliable = fg
    best = None
    for attempt in range(MAX_TRIES):
        out, mask, params = _FUNCS[kind](img, fgm, rng, scale)
        change = _mean_change(img, out, mask)
        if mask.any() and (best is None or change > best[3]):
            best = (out, mask, params, change, attempt)
        if mask.any() and change >= MIN_MEAN_CHANGE:
            break
    out, mask, params, change, attempt = best
    params.update({"type": kind, "gen_seed": int(gen_seed), "scale": scale, "attempts": attempt + 1,
                   "mean_gray_change": change, "accepted": change >= MIN_MEAN_CHANGE,
                   "foreground_reliable": reliable, "mask_area_frac": float(mask.mean())})
    return out, mask, params


def proxy_plan(n_val: int) -> list[tuple[int, str]]:
    """Per (category, seed): image i yields one geometric anomaly (cycling displacement, rotation, part_pose) and one
    non-geometric anomaly (CutPaste for even i, blob for odd i): 16 geometric + 16 non-geometric for 16 images."""
    out = []
    for i in range(n_val):
        out.append((i, GEOMETRIC[i % 3]))
        out.append((i, NON_GEOMETRIC[i % 2]))
    return out
