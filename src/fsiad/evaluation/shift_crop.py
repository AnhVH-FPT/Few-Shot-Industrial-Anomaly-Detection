"""Accepted proposal P4-3 (task 5.9): camera-shift robustness without artificial borders. Descriptive; no hypothesis.

The Phase 4 "shift" filled the uncovered border by reflection, which created structure that dominated the image score.
Here all images are cut to the same central window, MARGIN of the width and height away from every side:

* supports     window of the original image;
* ``clean``    window of the original test image;
* ``shifted``  window of the test image after the Phase 4 transform (3 degrees, 3% of width and height).

The window is checked to contain no filled pixel, so the shifted image shows only recorded content. This emulates a camera
with a smaller field of view that is moved by the shift. An anomalous image is dropped from BOTH conditions if its defect
has no pixel in one of the two windows. The test set is otherwise identical in the two conditions.

Every constant was fixed before the first run. Outputs: outputs/results/phase4_followup/shift_crop/units/.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from ..baselines.base import mean_top1p
from ..data.splits import load_split
from ..metrics.evaluate import evaluate_category, patch_map_to_pixels
from ..utils.atomic_io import atomic_write_json
from ..utils.checkpoint import ResumableState
from ..utils.paths import CHECKPOINTS, RESULTS
from ..utils.seeding import environment_fingerprint, seed_everything
from .baseline_runner import load_rgb, load_test_category
from .h6_runner import CoarsePrimary
from .phase4_primary import CORR_SHOTS, corrupt

OUT = RESULTS / "phase4_followup" / "shift_crop"
MARGIN = 0.08
CONDITIONS = ("clean", "shifted")


def window(shape: tuple[int, int]) -> tuple[slice, slice]:
    h, w = shape
    my, mx = int(np.ceil(MARGIN * h)), int(np.ceil(MARGIN * w))
    return slice(my, h - my), slice(mx, w - mx)


def window_is_border_free(shape: tuple[int, int]) -> bool:
    """True if no pixel of the window is interpolated from outside the original image."""
    h, w = shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)
    M[:, 2] += (0.03 * w, 0.03 * h)
    valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    return bool((valid[window(shape)] == 255).all())


def views(img: np.ndarray, mask: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    win = window(img.shape[:2])
    si, sm = corrupt(img, mask, "shift")
    return {"clean": (np.ascontiguousarray(img[win]), np.ascontiguousarray(mask[win])),
            "shifted": (np.ascontiguousarray(si[win]), np.ascontiguousarray(sm[win]))}


def unit_path(ds: str, k: int, seed: int, cat: str):
    return OUT / "units" / ds / f"k{k}" / f"seed{seed}" / f"{cat}.json"


def _prepare(sys_: CoarsePrimary, test: dict, cat: str) -> tuple[dict, list[int], int]:
    reps, labels, types, dropped = {c: {"tok": [], "masks": []} for c in CONDITIONS}, [], [], 0
    checked: set = set()
    for img, gt, y, t in zip(test["images"], test["masks"], test["labels"], test["defect_types"]):
        if img.shape[:2] not in checked:
            if not window_is_border_free(img.shape[:2]):
                raise RuntimeError(f"the window contains filled pixels for image shape {img.shape[:2]}")
            checked.add(img.shape[:2])
        v = views(img, gt)
        if y == 1 and any(v[c][1].max() == 0 for c in CONDITIONS):
            dropped += 1
            continue
        for c in CONDITIONS:
            tok, grid, mask = sys_.coarse_tokens(v[c][0], cat)
            reps[c]["tok"].append((tok.cpu(), grid, mask))
            reps[c]["masks"].append(v[c][1])
        labels.append(int(y))
        types.append(t)
    return {"reps": reps, "labels": labels, "types": types}, labels, dropped


def run(datasets, seeds, auto_resume: bool, log) -> None:
    state = ResumableState(CHECKPOINTS / "shift_crop.state.json", resume=auto_resume, meta={"margin": MARGIN, "conditions": CONDITIONS})
    sys_ = CoarsePrimary(datasets[0])
    for ds in datasets:
        sys_.set_dataset(ds)
        for cat in load_split(ds, 1, seeds[0])["categories"]:
            todo = [(k, s) for s in seeds for k in CORR_SHOTS if not state.is_done(f"{ds}|{cat}|{k}|{s}")]
            if not todo:
                continue
            t0 = time.perf_counter()
            data, labels, dropped = _prepare(sys_, load_test_category(ds, cat), cat)
            for k, s in todo:
                seed_everything(s)
                sup = [load_rgb(p) for p in load_split(ds, k, s)["categories"][cat]["support"]]
                sys_.fit_image([np.ascontiguousarray(x[window(x.shape[:2])]) for x in sup], cat)
                res = {}
                for c in CONDITIONS:
                    rep = data["reps"][c]
                    d = [sys_.coarse_scores(tok.to(sys_.device), m) for tok, _, m in rep["tok"]]
                    maps = [patch_map_to_pixels(x.reshape(g), gt.shape) for x, (_, g, _), gt in zip(d, rep["tok"], rep["masks"])]
                    res[c] = evaluate_category(labels, np.array([mean_top1p(x) for x in d]), rep["masks"], maps, data["types"])
                atomic_write_json(unit_path(ds, k, s, cat), {
                    "dataset": ds, "category": cat, "k": k, "seed": s, "margin": MARGIN, "system": sys_.coarse.config(),
                    "n_images": len(labels), "n_anomalous": int(sum(labels)), "n_anomalous_dropped": dropped, "conditions": res,
                    "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                state.mark_done(f"{ds}|{cat}|{k}|{s}")
            log.info(f"shift_crop {ds}/{cat}: {len(labels)} images ({dropped} anomalous dropped), {len(todo)} units, "
                     f"{time.perf_counter() - t0:.0f} s; last I-AUROC clean {res['clean']['image_auroc']:.3f}, shifted {res['shifted']['image_auroc']:.3f}")
            del data
            torch.cuda.empty_cache()
