"""Frozen synthetic-anomaly generator for the development proxy (Phase 2, Step 2.3; plan Sections 3 and 5).

Four pre-declared anomaly types are generated on ``val_normal`` images only:

* ``displacement`` (geometric): a square component region is moved by 30-80% of its side; the vacated area is
  in-painted. Ground truth: union of the source and destination squares.
* ``rotation`` (geometric): a disk around a foreground point is rotated in place by 30-180 degrees (either
  direction). Ground truth: the disk.
* ``cutpaste`` (non-geometric): CutPaste-style patch transplantation (area 2-15%, aspect ratio 0.3-3.3, mild
  brightness/contrast jitter) [Li et al., CVPR 2021]. Ground truth: the pasted rectangle.
* ``blob`` (non-geometric): a smooth irregular blob covering 0.01%-2% of the image (log-uniform), with an
  intensity or texture change (darken, brighten, noise, color shift). Ground truth: the blob.

The generator is *frozen*: every anomaly is a pure function of (dataset, category, split seed, image index,
type) through a SHA-256-derived random seed. A recipe file stores the parameters and SHA-256 digests of the
produced image and mask, so the proxy can be regenerated and verified bit-exactly instead of being stored.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

TYPES = ("displacement", "rotation", "cutpaste", "blob")
GEOMETRIC = ("displacement", "rotation")
NON_GEOMETRIC = ("cutpaste", "blob")
GENERATOR_VERSION = "1.1"   # 1.1: DINOv2-PCA foreground passed in by the proxy (P2-4); 1.0: Otsu foreground
MIN_MEAN_CHANGE = 10.0   # mean absolute gray-level change inside the mask required to accept a sample
MAX_TRIES = 25


def generator_seed(dataset: str, category: str, seed: int, index: int, kind: str) -> int:
    key = f"fsiad-synthetic-v{GENERATOR_VERSION}|{dataset}|{category}|{seed}|{index}|{kind}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def foreground_mask(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Coarse object mask: Otsu threshold on the color distance to the median border color.

    Returns (mask, reliable). An unreliable mask (texture categories, cluttered scenes) is replaced by the full
    image, mirroring the reliability rule of the plan (Section 2.1).
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = max(2, min(small.shape[:2]) // 20)
    border = np.concatenate([small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
                             small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(small - np.median(border, axis=0), axis=2)
    d8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(cv2.GaussianBlur(d8, (5, 5), 0), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    frac = float(m.mean())
    ring = np.concatenate([m[:b].ravel(), m[-b:].ravel(), m[:, :b].ravel(), m[:, -b:].ravel()])
    reliable = 0.05 <= frac <= 0.95 and float(ring.mean()) < 0.5
    if not reliable:
        return np.ones((h, w), bool), False
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool), True


def _sample_center(fg: np.ndarray, margin: int, rng: np.random.Generator) -> tuple[int, int]:
    h, w = fg.shape
    inner = np.zeros_like(fg)
    if h > 2 * margin and w > 2 * margin:
        inner[margin:h - margin, margin:w - margin] = fg[margin:h - margin, margin:w - margin]
    ys, xs = np.nonzero(inner)
    if len(ys) == 0:
        return int(rng.integers(margin, max(margin + 1, h - margin))), int(rng.integers(margin, max(margin + 1, w - margin)))
    i = int(rng.integers(len(ys)))
    return int(ys[i]), int(xs[i])


def _gray(a: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _mean_change(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.abs(_gray(a) - _gray(b))[mask > 0].mean()) if mask.any() else 0.0


def _inpaint(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Telea in-painting computed at 1/4 resolution (speed), pasted back into the hole only."""
    h, w = hole.shape
    sw, sh = max(8, w // 4), max(8, h // 4)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    shole = cv2.resize(hole.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    shole = cv2.dilate(shole, np.ones((3, 3), np.uint8))
    filled = cv2.resize(cv2.inpaint(small, shole, 5, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_CUBIC)
    out = img.copy()
    out[hole > 0] = filled[hole > 0]
    return out


def _displacement(img, fg, rng):
    h, w = fg.shape
    s = min(h, w)
    a = int(round(rng.uniform(0.10, 0.25) * s))
    cy, cx = _sample_center(fg, a // 2 + 1, rng)
    y0, x0 = int(np.clip(cy - a // 2, 0, h - a)), int(np.clip(cx - a // 2, 0, w - a))
    ang = rng.uniform(0, 2 * np.pi)
    dist = rng.uniform(0.3, 0.8) * a
    y1 = int(np.clip(round(y0 + dist * np.sin(ang)), 0, h - a))
    x1 = int(np.clip(round(x0 + dist * np.cos(ang)), 0, w - a))
    patch = img[y0:y0 + a, x0:x0 + a].copy()
    src = np.zeros((h, w), np.uint8)
    src[y0:y0 + a, x0:x0 + a] = 1
    out = _inpaint(img, src)
    out[y1:y1 + a, x1:x1 + a] = patch
    mask = src.copy()
    mask[y1:y1 + a, x1:x1 + a] = 1
    return out, mask, {"side": a, "src_yx": [y0, x0], "dst_yx": [y1, x1]}


def _rotation(img, fg, rng):
    h, w = fg.shape
    s = min(h, w)
    r = int(round(rng.uniform(0.08, 0.18) * s))
    cy, cx = _sample_center(fg, r + 1, rng)
    angle = float(rng.uniform(30, 180) * (1 if rng.random() < 0.5 else -1))
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (cx, cy), r, 1, -1)
    out = img.copy()
    out[mask > 0] = rot[mask > 0]
    return out, mask, {"radius": r, "center_yx": [cy, cx], "angle_deg": angle}


def _cutpaste(img, fg, rng):
    h, w = fg.shape
    area = rng.uniform(0.02, 0.15) * h * w
    aspect = float(np.exp(rng.uniform(np.log(0.3), np.log(1 / 0.3))))
    ph = int(np.clip(round(np.sqrt(area * aspect)), 4, h - 1))
    pw = int(np.clip(round(np.sqrt(area / aspect)), 4, w - 1))
    sy, sx = int(rng.integers(0, h - ph + 1)), int(rng.integers(0, w - pw + 1))
    cy, cx = _sample_center(fg, 0, rng)
    dy, dx = int(np.clip(cy - ph // 2, 0, h - ph)), int(np.clip(cx - pw // 2, 0, w - pw))
    patch = img[sy:sy + ph, sx:sx + pw].astype(np.float32)
    bright, contrast = rng.uniform(-0.1, 0.1) * 255, rng.uniform(0.9, 1.1)
    mean = patch.mean(axis=(0, 1), keepdims=True)
    patch = np.clip((patch - mean) * contrast + mean + bright, 0, 255).astype(np.uint8)
    out = img.copy()
    out[dy:dy + ph, dx:dx + pw] = patch
    mask = np.zeros((h, w), np.uint8)
    mask[dy:dy + ph, dx:dx + pw] = 1
    return out, mask, {"size_hw": [ph, pw], "src_yx": [sy, sx], "dst_yx": [dy, dx],
                       "brightness": float(bright), "contrast": float(contrast)}


def _blob(img, fg, rng):
    h, w = fg.shape
    frac = float(np.exp(rng.uniform(np.log(1e-4), np.log(2e-2))))
    area = frac * h * w
    aspect = rng.uniform(0.3, 1.0)
    ax = max(2.0, np.sqrt(area / (np.pi * aspect)))
    ay = max(2.0, ax * aspect)
    margin = int(np.ceil(ax * 1.6)) + 2
    cy, cx = _sample_center(fg, margin, rng)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = rng.uniform(0, np.pi)
    u = ((xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)) / ax
    v = (-(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)) / ay
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(1.0, ax / 3))
    noise /= noise.std() + 1e-8
    mask = ((u ** 2 + v ** 2) < 1.0 + 0.35 * noise).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:  # keep the component containing the center (or the largest)
        keep = lab[cy, cx] if lab[cy, cx] > 0 else 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        mask = (lab == keep).astype(np.uint8)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)[..., None]
    mode = ["darken", "brighten", "noise", "color"][int(rng.integers(4))]
    f = img.astype(np.float32)
    if mode == "darken":
        t = f * rng.uniform(0.3, 0.7)
    elif mode == "brighten":
        t = f + (255 - f) * rng.uniform(0.3, 0.7)
    elif mode == "noise":
        t = f + cv2.GaussianBlur(rng.standard_normal(f.shape).astype(np.float32), (0, 0), 1.0) * 40
    else:
        t = f + rng.uniform(-80, 80, size=(1, 1, 3)).astype(np.float32)
    out = np.clip(f * (1 - alpha) + t * alpha, 0, 255).astype(np.uint8)
    return out, mask, {"target_area_frac": frac, "center_yx": [cy, cx], "mode": mode}


_FUNCS = {"displacement": _displacement, "rotation": _rotation, "cutpaste": _cutpaste, "blob": _blob}


def synthesize(img: np.ndarray, kind: str, gen_seed: int,
               fg: tuple[np.ndarray, bool] | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """img: (H, W, 3) uint8 RGB -> (anomalous image, binary mask uint8, parameter record).

    ``fg``: (foreground mask, reliable) supplied by the caller (v1.1: DINOv2-PCA foreground stored in the recipe);
    when omitted, the v1.0 Otsu foreground is used.
    """
    if kind not in _FUNCS:
        raise ValueError(kind)
    rng = np.random.default_rng(gen_seed)
    fg, reliable = fg if fg is not None else foreground_mask(img)
    best = None
    for attempt in range(MAX_TRIES):
        out, mask, params = _FUNCS[kind](img, fg, rng)
        change = _mean_change(img, out, mask)
        if mask.any() and (best is None or change > best[3]):
            best = (out, mask, params, change, attempt)
        if mask.any() and change >= MIN_MEAN_CHANGE:
            break
    out, mask, params, change, attempt = best
    params.update({"type": kind, "gen_seed": int(gen_seed), "attempts": attempt + 1, "mean_gray_change": change,
                   "accepted": change >= MIN_MEAN_CHANGE, "foreground_reliable": reliable,
                   "mask_area_frac": float(mask.mean())})
    return out, mask, params


def proxy_plan(n_val: int) -> list[tuple[int, str]]:
    """Pre-declared proxy composition per (category, seed): every val_normal image i yields one geometric anomaly
    (displacement for even i, rotation for odd i) and one non-geometric anomaly (CutPaste for even i, blob for odd i);
    with 16 val_normal images this gives 16 geometric + 16 non-geometric anomalies (plan Section 5)."""
    out = []
    for i in range(n_val):
        out.append((i, GEOMETRIC[i % 2]))
        out.append((i, NON_GEOMETRIC[i % 2]))
    return out
