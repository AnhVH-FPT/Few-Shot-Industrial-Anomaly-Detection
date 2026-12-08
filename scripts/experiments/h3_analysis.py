"""Phase 4 / Step 4.4: H3' (label-free operating points, P4), plan v5 Section 11.5. Reads only the per-unit files of
fsiad.evaluation.phase4_primary (outputs/results/phase4/p4_scores/); it reads no image.

Endpoint (i), confirmatory. For each (K, seed) and each source dataset S in {MVTec AD, VisA}, one image threshold is
the split-conformal (1 - alpha) quantile of the pooled val_normal image scores of all categories of S
(support-normalized: (s - median) / IQR of the category's leave-one-support-out or block image scores; raw control:
the identical procedure on raw scores). It is applied unchanged to every category of the target dataset T. The
realized image FAR on T's normal test images gives one FAR per category; the endpoint is its across-category standard
deviation. Test: raw spread vs normalized spread, paired over the 20 (K, seed) pairs, two-sided Wilcoxon (pratt).
Main family (Holm): S -> T in {MVTec AD -> VisA, VisA -> MVTec AD} x alpha_img in {0.05, 0.10, 0.20} = 6 tests.
MPDD family (Holm): {MVTec AD, VisA} -> MPDD x alpha_img = 6 tests. Supported if the normalized spread is lower and
p_holm < 0.05 in every test of the main family.

Endpoint (ii), pre-registered criterion of plan Section 4.1. Per-category conformal risk control (CRC) of the
false-alarm area uses the category's own reference units only (K-shot discipline): K leave-one-support-out maps for
K >= 2 and 4 spatial blocks for K = 1. With loss bound B = 1 the bound is infeasible whenever 1 / (n + 1) > alpha_area;
with n <= 8 this holds for every alpha_area in {0.1%, 0.5%, 1%}. The cell table records the infeasibility; the
success criterion (realized area <= 1.5 alpha_area in >= 80% of the (category, K >= 2) cells) is evaluated with
infeasible cells counted as not controlled.

Exploratory addition (not pre-registered; labeled as such): cross-dataset CRC with the source dataset's pooled
normalized val_normal maps as calibration units (n = number of pooled val_normal images), applied to the target's
normalized maps, with the same success criterion.

Output: outputs/results/phase4/h3_results.json
"""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.metrics.calibration import far_spread, realized_far, split_conformal_threshold
from fsiad.metrics.stats import bootstrap_median_ci, rank_biserial, test_family
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint

P4 = RESULTS / "phase4" / "p4_scores"
OUT = RESULTS / "phase4" / "h3_results.json"
SHOTS = (1, 2, 4, 8)
SEEDS = (42, 123, 456, 789, 2026)
ALPHA_IMG = (0.05, 0.10, 0.20)
ALPHA_AREA = (0.001, 0.005, 0.01)
MAIN = (("mvtec_ad", "visa"), ("visa", "mvtec_ad"))
MPDD = (("mvtec_ad", "mpdd"), ("visa", "mpdd"))


def load(ds, k, s):
    cats = list(load_split(ds, 1, 42)["categories"])
    return {c: json.loads((P4 / ds / f"k{k}" / f"seed{s}" / f"{c}.json").read_text(encoding="utf-8")) for c in cats}


def norm_img(u, x):
    mu, tau = u["normalizers"]["image"]
    return (np.asarray(x, float) - mu) / tau


def frac_above(tail_vals, fracs, x):
    """Fraction of pixels above x from a stored tail curve (values decreasing in fracs)."""
    v = np.asarray(tail_vals, float)[::-1]
    f = np.asarray(fracs, float)[::-1]
    if x >= v[-1]:
        return 0.0
    return float(np.interp(x, v, f))


def crc_lambda(unit_tails, fracs, alpha):
    n = len(unit_tails)
    if n == 0 or 1.0 / (n + 1) > alpha:
        return float("inf"), False
    grid = np.unique(np.concatenate([np.asarray(t, float) for t in unit_tails]))
    ok = lambda lam: n / (n + 1) * np.mean([frac_above(t, fracs, lam) for t in unit_tails]) + 1.0 / (n + 1) <= alpha  # noqa: E731
    lo, hi = 0, len(grid) - 1          # the risk is non-increasing in lambda: binary search for the smallest feasible
    if not ok(grid[hi]):
        return float(grid[hi]), True
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(grid[mid]):
            hi = mid
        else:
            lo = mid + 1
    return float(grid[lo]), True


def norm_tail(u, tail):
    mu, tau = u["normalizers"]["coarse"]
    return (np.asarray(tail, float) - mu) / tau


def paired_test(name_pairs: dict) -> dict:
    comps, extra = {}, {}
    for n, (raw, nrm) in name_pairs.items():
        diff = np.asarray(raw) - np.asarray(nrm)
        comps[n] = (raw, nrm)
        lo, hi = bootstrap_median_ci(diff)
        extra[n] = {"n_pairs": len(diff), "median_raw_minus_norm_spread": float(np.median(diff)),
                    "ci95": [lo, hi], "rank_biserial": rank_biserial(diff),
                    "mean_spread_raw": float(np.mean(raw)), "mean_spread_norm": float(np.mean(nrm))}
    fam = test_family(comps)
    for n, t in fam["tests"].items():
        t.update(extra[n])
        t["normalized_reduces_spread"] = bool(t["reject_h0"] and extra[n]["median_raw_minus_norm_spread"] > 0)
    return fam


def main() -> None:
    log = get_logger("h3_analysis")
    data = {(ds, k, s): load(ds, k, s) for ds in ("mvtec_ad", "visa", "mpdd") for k in SHOTS for s in SEEDS}
    cells, spreads = {}, {}
    for src, tgt in MAIN + MPDD:
        for a in ALPHA_IMG:
            raw_sp, nrm_sp = [], []
            for k in SHOTS:
                for s in SEEDS:
                    S, T = data[(src, k, s)], data[(tgt, k, s)]
                    pr = np.concatenate([u["val_normal_image_scores_raw"] for u in S.values()])
                    pn = np.concatenate([norm_img(u, u["val_normal_image_scores_raw"]) for u in S.values()])
                    tr, okr = split_conformal_threshold(pr, a)
                    tn, okn = split_conformal_threshold(pn, a)
                    far_r, far_n = {}, {}
                    for c, u in T.items():
                        y = np.asarray(u["test_labels"])
                        sc = np.asarray(u["test_image_scores_raw"])
                        far_r[c] = realized_far(sc[y == 0], tr)
                        far_n[c] = realized_far(norm_img(u, sc[y == 0]), tn)
                    fr, fn = far_spread(far_r), far_spread(far_n)
                    raw_sp.append(fr["std"])
                    nrm_sp.append(fn["std"])
                    cells[f"{src}->{tgt}|a{a}|k{k}|s{s}"] = {"thr_raw": tr, "thr_norm": tn, "feasible": okr and okn,
                                                             "far_raw": far_r, "far_norm": far_n,
                                                             "spread_raw": fr, "spread_norm": fn}
            spreads[f"{src}->{tgt}|a{a}"] = (raw_sp, nrm_sp)
    fam_main = paired_test({n: v for n, v in spreads.items() if n.split("|")[0] in ("mvtec_ad->visa", "visa->mvtec_ad")})
    fam_mpdd = paired_test({n: v for n, v in spreads.items() if n.split("|")[0].endswith("->mpdd")})
    supported_i = all(t["normalized_reduces_spread"] for t in fam_main["tests"].values())
    # ---- endpoint (ii): per-category CRC with the category's own reference units
    area_cells = {}
    for ds in ("mvtec_ad", "visa", "mpdd"):
        for k in SHOTS:
            for c in data[(ds, k, SEEDS[0])]:
                n = data[(ds, k, SEEDS[0])][c]["per_category_crc_units"]
                area_cells[f"{ds}|{c}|k{k}"] = {"n_units": n, **{f"a{a}": {"feasible": not (1.0 / (n + 1) > a)}
                                                                 for a in ALPHA_AREA}}
    crit_ii = {}
    for a in ALPHA_AREA:
        sel = [v for key, v in area_cells.items() if not key.endswith("|k1") and not key.startswith("mpdd")]
        ok = [v[f"a{a}"]["feasible"] for v in sel]   # infeasible cells cannot be controlled
        crit_ii[f"a{a}"] = {"n_cells_k_ge_2": len(sel), "n_feasible": int(sum(ok)),
                            "fraction_controlled_upper_bound": float(np.mean(ok)), "criterion_80pct_met": bool(np.mean(ok) >= 0.8)}
    # ---- exploratory: cross-dataset CRC from pooled source val_normal maps
    expl = {}
    for src, tgt in MAIN + MPDD:
        for a in ALPHA_AREA:
            per_cell = {}
            for k in SHOTS:
                lam_list = []
                for s in SEEDS:
                    S, T = data[(src, k, s)], data[(tgt, k, s)]
                    fr = next(iter(S.values()))["tail_fracs"]
                    units = [norm_tail(u, t) for u in S.values() for t in u["val_normal_tails_raw"]]
                    lam, ok = crc_lambda(units, fr, a)
                    lam_list.append((lam, ok, len(units)))
                    for c, u in T.items():
                        area = (float(np.mean([frac_above(norm_tail(u, t), fr, lam) for t in u["test_normal_tails_raw"]]))
                                if ok else float("nan"))
                        per_cell.setdefault(f"{c}|k{k}", []).append(area)
                expl.setdefault(f"{src}->{tgt}|a{a}", {})[f"k{k}"] = {"lambda": [x[0] for x in lam_list],
                                                                     "feasible": all(x[1] for x in lam_list),
                                                                     "n_units": lam_list[0][2]}
            cellmean = {c: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for c, v in per_cell.items()}
            ge2 = {c: v for c, v in cellmean.items() if not c.endswith("|k1")}
            ctrl = [np.isfinite(v) and v <= 1.5 * a for v in ge2.values()]
            expl[f"{src}->{tgt}|a{a}"]["cells_mean_realized_area"] = cellmean
            expl[f"{src}->{tgt}|a{a}"]["fraction_cells_k_ge_2_within_1.5_alpha"] = float(np.mean(ctrl))
            expl[f"{src}->{tgt}|a{a}"]["mean_realized_area_k_ge_2"] = float(np.nanmean(list(ge2.values()))) if ge2 else float("nan")
    # ---- descriptive: mean realized FAR at the transferred thresholds
    desc = {}
    for key, v in cells.items():
        d, a, k, s = key.split("|")
        desc.setdefault(f"{d}|{a}|{k}", {"far_raw": [], "far_norm": []})
        desc[f"{d}|{a}|{k}"]["far_raw"].append(v["spread_raw"]["mean"])
        desc[f"{d}|{a}|{k}"]["far_norm"].append(v["spread_norm"]["mean"])
    desc = {k: {m: float(np.mean(x)) for m, x in v.items()} for k, v in desc.items()}
    res = {"hypothesis": "H3' (plan v5, Section 11.5)", "endpoint_i_main_family": fam_main,
           "endpoint_i_mpdd_family": fam_mpdd, "endpoint_i_supported": supported_i,
           "endpoint_ii_per_category_crc": {"criterion": crit_ii, "cells": area_cells,
                                             "note": "1/(n+1) > alpha for n <= 8: per-category CRC is infeasible"},
           "endpoint_ii_exploratory_cross_dataset_crc": expl, "mean_realized_far": desc, "cells": cells,
           "supported": bool(supported_i and all(v["criterion_80pct_met"] for v in crit_ii.values())),
           "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    for n, t in fam_main["tests"].items():
        log.info(f"H3' {n}: spread raw {t['mean_spread_raw']:.4f} norm {t['mean_spread_norm']:.4f} p_holm {t['p_holm']:.3g}")
    log.info(f"H3' endpoint (i) supported={supported_i}; overall supported={res['supported']}")


if __name__ == "__main__":
    main()
