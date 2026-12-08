"""Final-evaluation entry point for Step 4.6: failure cases and heat maps (plan Section 7, Step 4.5 of the original
roadmap; plan v5, Section 11.6). Selection is automatic and declared before rendering:

1. Categories: per dataset, the three categories with the largest I-AUROC deficit of the primary system relative to
   the best other core system of the D1 benchmark (category means over seeds at K = 1; outputs/results/d1_benchmark.json).
2. Images: in each selected category, at K = 1 and seed 42, the highest-scoring normal test image (false alarm) and
   the lowest-scoring anomalous test image (miss) of the primary system.
3. Panels: image with ground-truth contour; primary-system map (448 px); foveated map at B*; single 672-px map.
   Maps are shown after the shared upsampling and smoothing, each with its own color range.

Output: outputs/figures/phase4/failure_cases_<dataset>.{pdf,png} and outputs/results/phase4/failure_cases.json.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from ..baselines.base import mean_top1p
from ..data.splits import load_split
from ..metrics.evaluate import patch_map_to_pixels
from ..models.foveated import FoveatedPrimary
from ..utils.atomic_io import atomic_write_json
from ..utils.paths import RESULTS
from .baseline_runner import load_rgb, load_test_category

PRIMARY = "anomalydino_vitb14_agnostic"


def select_categories(d1: dict, ds: str, n: int = 3) -> list[dict]:
    core = [m for m in d1["systems"] if m not in d1["sensitivity_systems"] and m != PRIMARY]
    prim = d1["table"][PRIMARY][ds]["k1"]["per_category_mean"]
    rows = []
    for c, v in prim.items():
        best = max(core, key=lambda m: d1["table"][m][ds]["k1"]["per_category_mean"][c]["image_auroc"])
        b = d1["table"][best][ds]["k1"]["per_category_mean"][c]["image_auroc"]
        rows.append({"category": c, "primary_iauroc": v["image_auroc"], "best_system": best, "best_iauroc": b,
                     "deficit": b - v["image_auroc"]})
    return sorted(rows, key=lambda r: -r["deficit"])[:n]


def render(ds: str, cases: list[dict], b_star: int, out_stem, log) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fov = FoveatedPrimary(ds, half=True, with_672=True)
    fov.set_dataset(ds)
    panels = []
    for case in cases:
        cat = case["category"]
        test = load_test_category(ds, cat)
        fov.fit([load_rgb(p) for p in load_split(ds, 1, 42)["categories"][cat]["support"]], cat)
        scores, info = [], []
        for img in test["images"]:
            tok, grid, mask = fov.coarse_tokens(img, cat)
            scores.append(mean_top1p(fov.coarse_scores(tok, mask)))
        y = np.asarray(test["labels"])
        s = np.asarray(scores)
        picks = [("false alarm", int(np.flatnonzero(y == 0)[np.argmax(s[y == 0])])),
                 ("miss", int(np.flatnonzero(y == 1)[np.argmin(s[y == 1])]))]
        for kind, i in picks:
            img, gt = test["images"][i], test["masks"][i]
            _, m_coarse = fov.infer(img, cat, 0)
            _, m_fov = fov.infer(img, cat, b_star)
            r672 = fov.single672.score(fov.single672.prepare_test([img], cat))
            maps = [patch_map_to_pixels(m, gt.shape) for m in (m_coarse, m_fov, r672.patch_maps[0])]
            panels.append({"category": cat, "kind": kind, "image": img, "gt": gt, "maps": maps,
                           "score": float(s[i]), "path": test["paths"][i]})
            info.append({"kind": kind, "path": test["paths"][i], "primary_image_score": float(s[i]),
                         "defect_type": test["defect_types"][i]})
        case["images"] = info
    fig, axes = plt.subplots(len(panels), 4, figsize=(7.2, 1.85 * len(panels)))
    titles = ("Image + ground truth", "Primary (448 px)", f"Foveated (B = {b_star})", "Single pass (672 px)")
    for r, p in enumerate(panels):
        ax = axes[r, 0]
        ax.imshow(p["image"])
        cnt, _ = cv2.findContours((p["gt"] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnt:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color="#e8443a", lw=0.8)
        ax.set_ylabel(f"{p['category']}\n{p['kind']}", fontsize=6)
        for j, m in enumerate(p["maps"]):
            axes[r, j + 1].imshow(m, cmap="magma")
        for j in range(4):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
            if r == 0:
                axes[r, j].set_title(titles[j], fontsize=7)
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    log.info(f"failure cases {ds}: {len(panels)} panels -> {out_stem}")
    return cases


def run(figure_dir, log) -> dict:
    d1 = json.loads((RESULTS / "d1_benchmark.json").read_text(encoding="utf-8"))
    b_star = json.loads((RESULTS / "phase4" / "profile_phase4.json").read_text(encoding="utf-8"))["summary"]["B_star"]
    res = {"rule": __doc__.split("Selection is automatic")[1].strip(), "B_star": b_star, "datasets": {}}
    for ds in ("mvtec_ad", "visa", "mpdd"):
        cases = select_categories(d1, ds)
        res["datasets"][ds] = render(ds, cases, b_star, figure_dir / f"failure_cases_{ds}", log)
    atomic_write_json(RESULTS / "phase4" / "failure_cases.json", res)
    return res
