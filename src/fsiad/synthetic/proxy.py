"""Development-proxy recipes: build, store and regenerate (with SHA-256 verification) synthetic anomalies.

A recipe ``outputs/synthetic/<dataset>/<category>/seed<seed>.json`` lists the val_normal images (label 0) and the
synthetic anomalies (label 1) of one (dataset, category, seed). Images are regenerated on demand by
``materialize``; the stored digests make any change of the generator or of the source images a loud error.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.splits import load_split
from ..utils.atomic_io import atomic_write_json, read_json
from ..utils.paths import OUTPUTS, absolute
from .foreground import decode_grid, dino_foreground_grid, encode_grid, grid_to_pixels
from . import generator_v2 as g2
from .generator import GENERATOR_VERSION, GEOMETRIC, array_sha256, generator_seed, proxy_plan, synthesize

SYNTHETIC = OUTPUTS / "synthetic"
# v1.1 recipes live in a versioned folder; the superseded v1.0 recipes stay in outputs/synthetic/<dataset>/ for audit.
RECIPES = SYNTHETIC / f"v{GENERATOR_VERSION}"


def recipe_path(dataset: str, category: str, seed: int, version: str = GENERATOR_VERSION, scale: float = 1.0) -> Path:
    if version == g2.GENERATOR_VERSION:
        return SYNTHETIC / f"v{version}" / f"scale{scale:.2f}" / dataset / category / f"seed{seed}.json"
    return RECIPES / dataset / category / f"seed{seed}.json"


def load_rgb(relpath: str) -> np.ndarray:
    return np.asarray(Image.open(absolute(relpath)).convert("RGB"))


def build_recipe(dataset: str, category: str, seed: int) -> dict:
    val = load_split(dataset, 1, seed)["categories"][category]["val_normal"]
    items = []
    cache: dict[int, np.ndarray] = {}
    fg_rec: dict[int, dict] = {}
    for i, kind in proxy_plan(len(val)):
        img = cache.setdefault(i, load_rgb(val[i]))
        if i not in fg_rec:
            fg_rec[i] = encode_grid(dino_foreground_grid(img))
        fg = grid_to_pixels(decode_grid(fg_rec[i]), img.shape[:2])
        gs = generator_seed(dataset, category, seed, i, kind)
        out, mask, params = synthesize(img, kind, gs, fg=fg)
        items.append({"id": f"{i:02d}_{kind}", "source": val[i], "label": 1, "type": kind, "foreground": fg_rec[i],
                      "geometric": kind in GEOMETRIC, "gen_seed": gs, "params": params,
                      "image_sha256": array_sha256(out), "mask_sha256": array_sha256(mask)})
    recipe = {"generator_version": GENERATOR_VERSION, "dataset": dataset, "category": category, "seed": seed,
              "normals": [{"id": f"{i:02d}_normal", "source": v, "label": 0} for i, v in enumerate(val)],
              "anomalies": items, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(recipe_path(dataset, category, seed), recipe)
    return recipe


def build_recipe_v2(dataset: str, category: str, seed: int, scale: float = 1.0) -> dict:
    """Proxy v2.0 recipe (plan amendment v3). Reuses the stored v1.1 DINOv2-PCA foreground when available."""
    val = load_split(dataset, 1, seed)["categories"][category]["val_normal"]
    old = read_json(recipe_path(dataset, category, seed))
    fg_rec: dict[int, dict] = {}
    if old:
        for it in old["anomalies"]:
            fg_rec.setdefault(int(it["id"][:2]), it["foreground"])
    items, cache = [], {}
    for i, kind in g2.proxy_plan(len(val)):
        img = cache.setdefault(i, load_rgb(val[i]))
        if i not in fg_rec:
            fg_rec[i] = encode_grid(dino_foreground_grid(img))
        fg = grid_to_pixels(decode_grid(fg_rec[i]), img.shape[:2])
        gs = g2.generator_seed(dataset, category, seed, i, kind, scale)
        out, mask, params = g2.synthesize(img, kind, gs, fg=fg, scale=scale)
        items.append({"id": f"{i:02d}_{kind}", "source": val[i], "label": 1, "type": kind, "foreground": fg_rec[i],
                      "geometric": kind in g2.GEOMETRIC, "gen_seed": gs, "generator_version": g2.GENERATOR_VERSION,
                      "scale": scale, "params": params,
                      "image_sha256": array_sha256(out), "mask_sha256": array_sha256(mask)})
    recipe = {"generator_version": g2.GENERATOR_VERSION, "scale": scale, "dataset": dataset, "category": category,
              "seed": seed, "normals": [{"id": f"{i:02d}_normal", "source": v, "label": 0} for i, v in enumerate(val)],
              "anomalies": items, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(recipe_path(dataset, category, seed, g2.GENERATOR_VERSION, scale), recipe)
    return recipe


def load_recipe(dataset: str, category: str, seed: int, version: str = GENERATOR_VERSION, scale: float = 1.0) -> dict:
    r = read_json(recipe_path(dataset, category, seed, version, scale))
    if r is None:
        raise FileNotFoundError(f"no proxy recipe for {dataset}/{category}/seed{seed}; run build_synthetic_proxy.py")
    return r


def materialize(item: dict, verify: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (image uint8 RGB, mask uint8) for a recipe entry (normal or anomaly)."""
    img = load_rgb(item["source"])
    if item["label"] == 0:
        return img, np.zeros(img.shape[:2], np.uint8)
    fg = grid_to_pixels(decode_grid(item["foreground"]), img.shape[:2]) if "foreground" in item else None
    if item.get("generator_version") == g2.GENERATOR_VERSION:
        out, mask, _ = g2.synthesize(img, item["type"], item["gen_seed"], fg=fg, scale=item["scale"])
    else:
        out, mask, _ = synthesize(img, item["type"], item["gen_seed"], fg=fg)
    if verify and (array_sha256(out) != item["image_sha256"] or array_sha256(mask) != item["mask_sha256"]):
        raise RuntimeError(f"synthetic sample {item['id']} of {item['source']} does not reproduce its recorded digest")
    return out, mask
