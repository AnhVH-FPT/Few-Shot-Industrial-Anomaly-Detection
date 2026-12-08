"""Phase 4 / Steps 4.3 and 4.5: H2' (micro-defects, foveation) and H4' (edge-GPU efficiency), plan v5 Section 11.5.
Reads outputs/results/phase4/foveation/ (written by fsiad.evaluation.phase4_primary) and
outputs/results/phase4/profile_phase4.json; it reads no image.

H2'. Contrast: foveated inference at B* (from profile_phase4.json, fixed before any foveated test evaluation) vs the
single 672-px pass of the primary system. Unit: (category, seed); pairs with no ground-truth region in a bin are
dropped and counted. Two-sided Wilcoxon (pratt), Holm within each family.
* primary family: bin-wise AUPRO, bins < 0.1% and 0.1-1%, MVTec AD and VisA, K in {1, 2, 4, 8} (16 tests);
* secondary family: bin-wise P-AUROC, same cells (16 tests);
* MPDD confirmation family: bin-wise AUPRO (8 tests).
Supported if foveation is better with p_holm < 0.05 in every test of the primary family.
Descriptive: accuracy-latency curve (mean metric per B with the measured latency), and the reproducibility check that
B = 0 equals the Phase 2 result of the primary system.

H4'. Criteria of plan Section 4.1, evaluated on every profiling unit (declared here before reading the profile):
training-free operation; peak allocated VRAM < 4 GB at K = 8 (fitting and inference); mean latency <= 250 ms per
image. Systems: the primary system, AnomalyDINO ViT-S/14 agnostic, and the foveated system at every B.

Output: outputs/results/phase4/h2_h4_results.json
"""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import result_path
from fsiad.metrics.stats import bootstrap_median_ci, rank_biserial, test_family
from fsiad.models.foveated import BUDGETS
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint

FOV = RESULTS / "phase4" / "foveation"
PROFILE = RESULTS / "phase4" / "profile_phase4.json"
OUT = RESULTS / "phase4" / "h2_h4_results.json"
SHOTS = (1, 2, 4, 8)
SEEDS = (42, 123, 456, 789, 2026)
SMALL_BINS = ("<0.1%", "0.1-1%")
ALL_BINS = ("<0.1%", "0.1-1%", ">1%")


def units(ds, k):
    cats = list(load_split(ds, 1, 42)["categories"])
    return {(c, s): json.loads((FOV / ds / f"k{k}" / f"seed{s}" / f"{c}.json").read_text(encoding="utf-8"))
            for c in cats for s in SEEDS}


def family(data, datasets, metric, b_star):
    comps, extra = {}, {}
    for ds in datasets:
        for k in SHOTS:
            for b in SMALL_BINS:
                fv, ct = [], []
                for u in data[(ds, k)].values():
                    f = u["foveated"][str(b_star)]["p3_pixel_by_region_size"][b]
                    c = u["single_672"]["p3_pixel_by_region_size"][b]
                    if f["n_regions"] > 0 and np.isfinite(f[metric]) and np.isfinite(c[metric]):
                        fv.append(f[metric])
                        ct.append(c[metric])
                name = f"{ds}|k{k}|{b}"
                if len(fv) < 2:
                    extra[name] = {"n_pairs": len(fv), "skipped": True}
                    continue
                diff = np.asarray(fv) - np.asarray(ct)
                comps[name] = (fv, ct)
                lo, hi = bootstrap_median_ci(diff)
                extra[name] = {"n_pairs": len(fv), "median_diff_pts": 100 * float(np.median(diff)),
                               "ci95_pts": [100 * lo, 100 * hi], "rank_biserial": rank_biserial(diff),
                               "mean_foveated": 100 * float(np.mean(fv)), "mean_672": 100 * float(np.mean(ct))}
    fam = test_family(comps) if comps else {"tests": {}}
    for n, t in fam["tests"].items():
        t.update(extra[n])
        t["foveation_better"] = bool(t["reject_h0"] and t["median_diff_pts"] > 0)
    fam["skipped"] = {n: v for n, v in extra.items() if v.get("skipped")}
    return fam


def curve(data, ds, lat):
    out = {}
    for k in SHOTS:
        us = list(data[(ds, k)].values())
        row = {}
        for B in BUDGETS:
            m = [u["foveated"][str(B)] for u in us]
            row[f"B{B}"] = {"latency_ms": lat.get(f"foveated_B{B}"),
                            "aupro": 100 * float(np.mean([x["aupro"] for x in m])),
                            "pixel_auroc": 100 * float(np.mean([x["pixel_auroc"] for x in m])),
                            **{f"aupro_{b}": 100 * float(np.nanmean([x["p3_pixel_by_region_size"][b]["aupro"] for x in m]))
                               for b in ALL_BINS}}
        m = [u["single_672"] for u in us]
        row["single_672"] = {"latency_ms": lat.get("single_672"),
                             "aupro": 100 * float(np.mean([x["aupro"] for x in m])),
                             "pixel_auroc": 100 * float(np.mean([x["pixel_auroc"] for x in m])),
                             "image_auroc": 100 * float(np.mean([x["image_auroc"] for x in m])),
                             **{f"aupro_{b}": 100 * float(np.nanmean([x["p3_pixel_by_region_size"][b]["aupro"] for x in m]))
                                for b in ALL_BINS}}
        out[f"k{k}"] = row
    return out


def reproducibility(data):
    worst = {"image_auroc": 0.0, "aupro": 0.0, "pixel_auroc": 0.0}
    for (ds, k), us in data.items():
        for (c, s), u in us.items():
            p2 = json.loads(result_path("anomalydino_vitb14_agnostic", ds, k, s, c).read_text(encoding="utf-8"))["metrics"]
            for m in worst:
                worst[m] = max(worst[m], abs(u["foveated"]["0"][m] - p2[m]))
    return {"max_abs_diff_B0_vs_phase2_primary": worst}


def h4(profile):
    systems = ("primary_vitb14_448", "anomalydino_vits14_agnostic", *[f"foveated_B{b}" for b in BUDGETS])
    res = {}
    for s in systems:
        us = [u for u in profile["units"].values()]
        lat_ok = {f"{u['dataset']}|{u['category']}|k{u['k']}": u["systems"][s]["latency_ms"]["mean"] <= 250.0 for u in us}
        vram_ok = {f"{u['dataset']}|{u['category']}|k{u['k']}": u["systems"][s]["peak_vram_gb"] < 4.0 for u in us if u["k"] == 8}
        res[s] = {"training_free": True,
                  "latency_ms_by_unit": {f"{u['dataset']}|{u['category']}|k{u['k']}": u["systems"][s]["latency_ms"]["mean"] for u in us},
                  "peak_vram_gb_by_unit": {f"{u['dataset']}|{u['category']}|k{u['k']}": u["systems"][s]["peak_vram_gb"] for u in us},
                  "latency_criterion_all_units": all(lat_ok.values()), "latency_units_failing": [k for k, v in lat_ok.items() if not v],
                  "vram_criterion_all_k8_units": all(vram_ok.values()),
                  "supported": all(lat_ok.values()) and all(vram_ok.values())}
    return res


def main() -> None:
    log = get_logger("h2_h4_analysis")
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    b_star = profile["summary"]["B_star"]
    lat = profile["summary"]["mean_latency_ms_over_units"]
    data = {(ds, k): units(ds, k) for ds in ("mvtec_ad", "visa", "mpdd") for k in SHOTS}
    prim = family(data, ("mvtec_ad", "visa"), "aupro", b_star)
    sec = family(data, ("mvtec_ad", "visa"), "pixel_auroc", b_star)
    mp = family(data, ("mpdd",), "aupro", b_star)
    supported = bool(prim["tests"]) and all(t["foveation_better"] for t in prim["tests"].values())
    res = {"hypothesis": "H2' and H4' (plan v5, Section 11.5)", "B_star": b_star,
           "latency_matched": profile["summary"]["latency_matched"],
           "h2_primary_family_aupro": prim, "h2_secondary_family_pixel_auroc": sec, "h2_mpdd_family_aupro": mp,
           "h2_supported": supported,
           "accuracy_latency_curve": {ds: curve(data, ds, lat) for ds in ("mvtec_ad", "visa", "mpdd")},
           "reproducibility": reproducibility(data), "h4": h4(profile),
           "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    for n, t in prim["tests"].items():
        log.info(f"H2' {n}: fov {t['mean_foveated']:.1f} vs 672 {t['mean_672']:.1f}, median {t['median_diff_pts']:+.2f}, "
                 f"p_holm {t['p_holm']:.3g} (n={t['n_pairs']})")
    log.info(f"H2' supported={supported}; reproducibility {res['reproducibility']}")
    log.info("H4' " + "; ".join(f"{s}: {v['supported']}" for s, v in res["h4"].items()))


if __name__ == "__main__":
    main()
