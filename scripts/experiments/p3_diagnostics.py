"""Phase 3, exploratory diagnostics after the NO-GO of task 3.3 (not confirmatory; no plan change).

Data, configurations and variants are exactly those of the Go/No-Go pilot (scripts/experiments/go_no_go.py): the
geometry categories G, seeds {42, 123, 456, 789, 2026}, K in {1, 2}, proxy v2.0 on val_normal, the hashed selected
configuration of each dataset. No test split and no MPDD data are read.

Questions:
Q1 (component ablation). Which component causes the harm? Variants: (a) position-agnostic, uncalibrated; (b) P1 only
   (calibrated, position-agnostic); (c) P2 only (uncalibrated, position-aware) at gamma in {0.5, 0.75, 1.0}; (e) the
   full method with the selected gamma. I-AUROC on geometric and non-geometric synthetic anomalies.
Q2 (mechanism of P2). On normal images only: for patches with a valid alignment hypothesis, how far is the
   position-agnostic nearest neighbour from the position the alignment predicts (Chebyshev distance in token units,
   anchor frame), and how much larger is the position-restricted distance d_pos than d_agn? Stratified by alignment
   confidence rho of the best hypothesis (< 0.3, 0.3-0.6, >= 0.6). If the agnostic neighbour of a normal patch is
   often far from the predicted position even under high-confidence alignment, the position constraint is wrong in
   principle for these categories (natural local variation, repeated structures), not only because of alignment error.

Output: outputs/results/p3_diagnostics.json (atomic; resumable per unit with --auto-resume).
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch

from fsiad.backbones.dinov2 import DINOv2Extractor
from fsiad.metrics.screening import auroc_batch
from fsiad.models import engine as E
from fsiad.models import pose_canonicalizer as pc
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, LOGS, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything
from go_no_go import G, SHOTS, load_selected
from select_hparams import SEEDS, unit_tensors

OUT = RESULTS / "p3_diagnostics.json"
CELLS = RESULTS / "p3_diagnostics_cells.json"
GAMMAS = (0.5, 0.75, 1.0)
RHO_BINS = ((0.0, 0.3), (0.3, 0.6), (0.6, 1.01))


def _valid_conf(ctx, recs, rho):
    return [r.confidence for r in recs
            if r.T_native is not None and r.n_inliers >= pc.MIN_INLIERS and r.confidence >= rho]


@torch.inference_mode()
def unit(ext, ds, cat, seed, cfg):
    tok, sup, masks, labels, types = unit_tensors(ext, ds, cat, seed, max(SHOTS))
    types = np.array(types)
    geo = np.array([t == "good" or t.startswith("geo_") for t in types])
    non = np.array([t == "good" or t.startswith("nongeo_") for t in types])
    good = np.where(types == "good")[0]
    L, tau, rho, w, q = cfg["L"], cfg["tau"], cfg["rho"], cfg["w"], cfg["q"]
    out = {}
    for K in SHOTS:
        ctx = E.build_context(sup, tok[L], K, L, [tau], ds, cat, seed)
        N, h, w_, C = tok[L].shape
        test = tok[L].reshape(N, h * w_, C)
        sig = torch.as_tensor(E.sigma_for(ctx, cfg["k_sigma"], cfg["r"]), device=test.device, dtype=torch.float32)
        axy, rel, frame, A, frames = E.memory_layout(ctx, tau, rho)
        per, hyps_all = [], []
        for i in range(N):
            hy = E.test_hyp_xy(ctx, ctx.test_hyps[tau][i], A, frames, rho)
            hyps_all.append(hy)
            per.append(E.distances(test[i], ctx, axy, rel, frame, hy, [w]))
        d_agn = torch.stack([p["d_agn"] for p in per])
        m_agn = torch.stack([p["m_agn"] for p in per])
        d_pos = torch.stack([p[w][0] for p in per])
        m_pos = torch.stack([p[w][1] for p in per])
        used = torch.stack([p[w][2] for p in per])
        maps = {"a": d_agn, "b": E.fuse(d_agn, m_agn, d_pos, m_pos, torch.zeros_like(used), sig, 1.0),
                "e": E.fuse(d_agn, m_agn, d_pos, m_pos, used, sig, cfg["gamma"])}
        for g in GAMMAS:
            maps[f"c{g}"] = E.fuse(d_agn, m_agn, d_pos, m_pos, used, None, g)
        names = list(maps)
        S = torch.stack([E.top_q(maps[n], q) for n in names])
        rec = {"geo": dict(zip(names, auroc_batch(S[:, geo], labels[geo]).tolist())),
               "nongeo": dict(zip(names, auroc_batch(S[:, non], labels[non]).tolist())),
               "used_frac": float(used.float().mean())}
        # Q2: mechanism on normal images (best = first valid hypothesis, ordered by match score)
        mxy = torch.as_tensor(axy, device=test.device, dtype=torch.float32)
        bins = {f"{lo:.1f}-{min(hi, 1.0):.1f}": {"n_images": 0, "disp": [], "ratio": []} for lo, hi in RHO_BINS}
        for i in good:
            conf = _valid_conf(ctx, ctx.test_hyps[tau][i], rho)
            if not hyps_all[i] or not conf:
                continue
            ax, inside, _ = hyps_all[i][0]
            pxy = torch.as_tensor(ax, device=test.device, dtype=torch.float32)
            sel = torch.as_tensor(inside, device=test.device) & used[i]
            if not sel.any():
                continue
            disp = (pxy[sel] - mxy[m_agn[i][sel]]).abs().amax(-1)
            ratio = d_pos[i][sel] / d_agn[i][sel].clamp_min(1e-6)
            for (lo, hi), key in zip(RHO_BINS, bins):
                if lo <= conf[0] < hi:
                    bins[key]["n_images"] += 1
                    bins[key]["disp"].append(disp.cpu().numpy())
                    bins[key]["ratio"].append(ratio.cpu().numpy())
        mech = {}
        for key, b in bins.items():
            if not b["disp"]:
                mech[key] = {"n_images": 0}
                continue
            dsp, rat = np.concatenate(b["disp"]), np.concatenate(b["ratio"])
            mech[key] = {"n_images": b["n_images"], "n_patches": int(dsp.size),
                         "frac_agn_nn_beyond_w": float(np.mean(dsp > w)), "median_disp_tokens": float(np.median(dsp)),
                         "p90_disp_tokens": float(np.percentile(dsp, 90)), "median_dpos_over_dagn": float(np.median(rat)),
                         "frac_dpos_over_dagn_gt_2": float(np.mean(rat > 2))}
        rec["mechanism_normals"] = mech
        out[str(K)] = rec
    return out


def summarize(cells):
    variants = ["a", "b"] + [f"c{g}" for g in GAMMAS] + ["e"]
    summ = {}
    for ds, cats in G.items():
        for K in SHOTS:
            keys = [f"{ds}|{c}|{s}" for c in cats for s in SEEDS if f"{ds}|{c}|{s}" in cells]
            row = {"n_units": len(keys)}
            for part in ("geo", "nongeo"):
                row[part] = {v: float(np.mean([cells[k][str(K)][part][v] for k in keys])) for v in variants}
            mech = {}
            for b in (f"{lo:.1f}-{min(hi, 1.0):.1f}" for lo, hi in RHO_BINS):
                ms = [cells[k][str(K)]["mechanism_normals"][b] for k in keys
                      if cells[k][str(K)]["mechanism_normals"][b].get("n_images", 0) > 0]
                if not ms:
                    mech[b] = {"n_images": 0}
                    continue
                wts = np.array([m["n_patches"] for m in ms], float)
                mech[b] = {"n_images": int(sum(m["n_images"] for m in ms)), "n_patches": int(wts.sum())}
                for f in ("frac_agn_nn_beyond_w", "median_disp_tokens", "median_dpos_over_dagn", "frac_dpos_over_dagn_gt_2"):
                    mech[b][f + "_patch_weighted_mean"] = float(np.average([m[f] for m in ms], weights=wts))
            row["mechanism_normals"] = mech
            per_cat = {}
            for c in cats:
                ck = [f"{ds}|{c}|{s}" for s in SEEDS if f"{ds}|{c}|{s}" in cells]
                per_cat[c] = {part: {v: float(np.mean([cells[k][str(K)][part][v] for k in ck])) for v in variants}
                              for part in ("geo", "nongeo")}
            row["per_category"] = per_cat
            summ[f"{ds}_k{K}"] = row
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("p3_diagnostics", run_log=LOGS / "runs" / "p3_diagnostics.log")
    state = ResumableState(CHECKPOINTS / "p3_diagnostics.state.json", resume=args.auto_resume)
    cells = (read_json(CELLS, {}) if args.auto_resume else {}) or {}
    ext = DINOv2Extractor("vitb14", layers=(11,), device="cuda", half=True)
    cfgs = {ds: load_selected(ds) for ds in G}
    for ds, cats in G.items():
        for cat in cats:
            for seed in SEEDS:
                key = f"{ds}|{cat}|{seed}"
                if state.is_done(key) and key in cells:
                    continue
                seed_everything(seed)
                t0 = time.perf_counter()
                cells[key] = unit(ext, ds, cat, seed, cfgs[ds])
                atomic_write_json(CELLS, cells)
                state.mark_done(key)
                log.info(f"{key} done in {time.perf_counter() - t0:.1f}s")
    res = {"status": "EXPLORATORY (post NO-GO; not part of any confirmatory hypothesis)",
           "variants": {"a": "position-agnostic, uncalibrated", "b": "P1 only: calibrated, position-agnostic",
                        "c<g>": "P2 only: uncalibrated, position-aware, fusion weight g",
                        "e": "full method (P2 + P1, selected gamma)"},
           "selected_configs": cfgs, "summary": summarize(cells), "environment": environment_fingerprint(),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    log.info("diagnostics written")


if __name__ == "__main__":
    main()
