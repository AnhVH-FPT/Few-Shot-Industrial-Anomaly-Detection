"""Reproducibility gates of Phase 2 (plan Section 6.1), run inside the final-evaluation package.

* Published-protocol check: AnomalyDINO-S, 448 px, MVTec AD, K = 1, with the authors' own reference protocol
  (the first / second / third training image of the sorted ``train/good`` folder, three runs) must reproduce the
  reported 96.5% I-AUROC (Damm et al., Table 2, extracted_results.json) within +/- 1.0 point. This evaluates a
  fixed published method and involves no selection.
* Determinism check: re-running stored (method, dataset, category, K, seed) units in a fresh process must
  reproduce every stored metric within 1e-6.
"""
from __future__ import annotations

import json
import math

import numpy as np

from ..data.splits import load_split
from ..utils.atomic_io import read_json
from ..utils.paths import DATA_RAW, LIT_CURATED
from .baseline_runner import compute_unit, load_test_category, result_path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def published_reference(cite_key: str = "damm2025anomalydino", method: str = "AnomalyDINO-S (448)",
                        dataset: str = "mvtec_ad", k: int = 1) -> dict:
    data = json.loads((LIT_CURATED / "extracted_results.json").read_text(encoding="utf-8"))
    for e in data["entries"]:
        if e.get("cite_key") == cite_key and e.get("method") == method and e.get("dataset") == dataset and e.get("k_shot") == k:
            return e
    raise KeyError("published reference not found in extracted_results.json")


def published_protocol_gate(build_method, log, runs: int = 3, tolerance: float = 1.0) -> dict:
    ref = published_reference()
    target = ref["metrics_pct"]["image_auroc"]["mean"]
    method = build_method()
    cats = list(load_split("mvtec_ad", 1, 42)["categories"])
    per_cat: dict[str, list[dict]] = {}
    for cat in cats:
        folder = DATA_RAW / "mvtec_ad" / cat / "train" / "good"
        files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
        test = load_test_category("mvtec_ad", cat)
        rep = method.prepare_test(test["images"], cat)
        per_cat[cat] = []
        for r in range(runs):
            sup = [f"data/raw/mvtec_ad/{cat}/train/good/{files[r]}"]
            m, _, _ = compute_unit(method, test, rep, cat, sup, seed=r)
            per_cat[cat].append({k: m[k] for k in ("image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "aupro")})
        log.info(f"published-protocol gate {cat}: I-AUROC {[round(x['image_auroc'] * 100, 1) for x in per_cat[cat]]}")
    run_means = {k: [float(np.mean([per_cat[c][r][k] for c in cats])) * 100 for r in range(runs)]
                 for k in ("image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "aupro")}
    mean = float(np.mean(run_means["image_auroc"]))
    return {"method": method.name, "config": method.config(), "protocol": "first/second/third sorted train/good image, 3 runs",
            "reference": {"cite_key": ref["cite_key"], "page": ref["page"], "table": ref["table"],
                          "excerpt": ref["excerpts"][0], "image_auroc_pct": target},
            "measured": {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "runs": v} for k, v in run_means.items()},
            "per_category": per_cat, "tolerance_pct": tolerance, "difference_pct": mean - target,
            "passed": abs(mean - target) <= tolerance}


def _numeric_leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _numeric_leaves(v, f"{prefix}{k}/")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield prefix.rstrip("/"), float(d)


def determinism_gate(build_method, units: list[tuple[str, str, str, int, int]], log, tol: float = 1e-6) -> dict:
    out = []
    cache = {}
    for name, ds, cat, k, seed in units:
        stored = read_json(result_path(name, ds, k, seed, cat))
        if stored is None:
            raise FileNotFoundError(f"no stored result for {name} {ds}/{cat} k{k} seed{seed}")
        if name not in cache:
            cache[name] = build_method(name)
        method = cache[name]
        if hasattr(method, "dataset"):
            method.dataset = ds
        test = load_test_category(ds, cat)
        rep = method.prepare_test(test["images"], cat)
        sup = load_split(ds, k, seed)["categories"][cat]["support"]
        m, _, _ = compute_unit(method, test, rep, cat, sup, seed)
        a, b = dict(_numeric_leaves(stored["metrics"])), dict(_numeric_leaves(m))
        diffs = [abs(a[x] - b[x]) for x in a if x in b and not (math.isnan(a[x]) and math.isnan(b[x]))]
        missing = sorted(set(a) ^ set(b))
        mx = max(diffs) if diffs else 0.0
        out.append({"method": name, "dataset": ds, "category": cat, "k": k, "seed": seed, "n_metrics": len(diffs),
                    "max_abs_diff": mx, "missing_keys": missing, "passed": mx <= tol and not missing})
        log.info(f"determinism {name} {ds}/{cat} k{k} seed{seed}: max |diff| = {mx:.2e}")
    return {"tolerance": tol, "units": out, "passed": all(u["passed"] for u in out)}
