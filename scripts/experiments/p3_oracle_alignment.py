"""Phase 3 follow-up (accepted proposal P3-3): oracle-alignment experiment. Exploratory, not confirmatory.

Question. The Phase 3 diagnostics showed that the position-aware score (P2) harms detection at full weight
(gamma = 1) and that the position-agnostic nearest neighbour of many normal patches lies outside the alignment
window w. Is the harm caused by alignment *error*, or would it persist with alignment that is as good as a global
similarity transform can be (intrinsic local variation between normal instances)?

Data. Exactly the Go/No-Go pilot data: geometry categories G, seeds {42, 123, 456, 789, 2026}, K in {1, 2}, proxy
v2.0 (scale 0.4445) built on val_normal, support images, and the hashed selected configuration of each dataset
(block set L, tau_c, rho_min, w, q). Scores are uncalibrated (P1 off) so that only the position term is studied. No
test split and no MPDD data are read.

Alignment modes, all scored with s = max(s_agn, gamma * s_pos), gamma in {0.5, 1.0}:
- ``est``: the pipeline's own top-2 hypotheses (as in the Go/No-Go).
- ``bestfit``: an oracle-favourable upper bound. For each image, a similarity transform is fitted by RANSAC
  (threshold w token units, scale range [0.8, 1.25], 2,000 iterations) to the correspondences "test token ->
  anchor coordinate of its position-agnostic nearest neighbour among anchor-frame memory tokens". It maximizes the
  number of tokens whose best match lies inside the window, which is exactly what the position term needs. If the
  position term still harms under this transform, no global similarity alignment can rescue it.
- Known-pose set ``kp_*``: every proxy image is warped by a known random rigid transform (rotation 5-25 degrees of
  random sign about the centre, translation up to 5% of each side, same canvas, median border fill), seeded per
  unit. ``kp_oracle`` composes the bestfit transform of the unwarped image with the known inverse warp, i.e. the
  alignment is exact relative to the unwarped image; ``kp_est`` runs the pipeline on the warped image; the ``a``
  entry of either is the position-agnostic score of the warped image. Tokens whose receptive field reaches the fill
  region of a warped image are excluded from scoring in every variant, so the fill cannot inflate normal scores. The gap kp_est vs kp_oracle is the cost of alignment estimation
  under a known pose change; the median token error of the estimate against the oracle is reported.

Output: outputs/results/p3_oracle_alignment.json (summary) and p3_oracle_alignment_cells.json (per unit);
resumable per unit with --auto-resume; atomic writes.
"""
from __future__ import annotations

import argparse
import time
import zlib

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import torch

from fsiad.backbones.dinov2 import DINOv2Extractor
from fsiad.metrics.screening import auroc_batch
from fsiad.models import engine as E
from fsiad.models import geometry as geo
from fsiad.models import pose_canonicalizer as pc
from fsiad.models.foreground import fit_foreground, foreground_mask
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, LOGS, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything
from go_no_go import G, SHOTS, load_selected
from select_hparams import SEEDS, proxy_data, supports

OUT = RESULTS / "p3_oracle_alignment.json"
CELLS = RESULTS / "p3_oracle_alignment_cells.json"
GAMMAS = (0.5, 1.0)
ROT_RANGE = (5.0, 25.0)
SHIFT_FRAC = 0.05
BESTFIT_ITERS = 2000


def known_warp(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Warp a resized image by a random rigid transform on the same canvas. Returns (warped image, token-unit
    transform warped grid -> original grid)."""
    h, w = img.shape[:2]
    ang = float(rng.uniform(*ROT_RANGE) * rng.choice([-1.0, 1.0]))
    tx, ty = rng.uniform(-SHIFT_FRAC, SHIFT_FRAC) * w, rng.uniform(-SHIFT_FRAC, SHIFT_FRAC) * h
    fwd = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]]) @ geo.rotation_about_center(ang, (w / 2, h / 2))
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))
    out = cv2.warpAffine(img, fwd[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=fill)
    P = pc.pixel_to_token()
    return out, P @ np.linalg.inv(fwd) @ np.linalg.inv(P)


def in_grid(xy: np.ndarray, h: int, w: int) -> np.ndarray:
    return (xy[:, 0] >= -0.5) & (xy[:, 0] <= w - 0.5) & (xy[:, 1] >= -0.5) & (xy[:, 1] <= h - 0.5)


def bestfit_T(test: torch.Tensor, fg: np.ndarray, ctx, axy, rel, frame, w: int, seed: int) -> np.ndarray | None:
    """Oracle-favourable similarity transform test grid -> anchor grid (see module docstring). Correspondences are
    restricted to foreground test tokens (fg, flattened), as in the pipeline, so that the background majority cannot
    dominate the consensus."""
    h, w_ = ctx.grid_hw
    anchor = torch.as_tensor(rel & (frame == 0), device=test.device)
    d = (1 - test.float() @ ctx.mem_tokens.float().T).masked_fill(~anchor[None], float("inf"))
    m = d.argmin(1).cpu().numpy()
    src, dst = pc.grid_xy(h, w_)[fg], axy[m][fg]
    r = geo.ransac_similarity(src, dst, threshold=float(w), max_iters=BESTFIT_ITERS, confidence=0.99999,
                              rng=np.random.default_rng(seed))
    return r.T


def score_set(test, ctx, axy, rel, frame, hyps, w, q, labels, geo_m, non_m, good, valid=None):
    """Scores of one image set under per-image hypothesis lists; AUROCs and normal-image mechanism statistics.
    valid (N, P) bool: tokens outside it (fill regions of warped images) get score 0 in every map."""
    per = [E.distances(test[i], ctx, axy, rel, frame, hyps[i], [w]) for i in range(len(hyps))]
    d_agn = torch.stack([p["d_agn"] for p in per])
    m_agn = torch.stack([p["m_agn"] for p in per])
    d_pos = torch.stack([p[w][0] for p in per])
    m_pos = torch.stack([p[w][1] for p in per])
    used = torch.stack([p[w][2] for p in per])
    maps = {"a": d_agn}
    for g in GAMMAS:
        maps[f"c{g}"] = E.fuse(d_agn, m_agn, d_pos, m_pos, used, None, g)
    if valid is not None:
        vt = torch.as_tensor(valid, device=test.device)
        maps = {n: v.masked_fill(~vt, 0.0) for n, v in maps.items()}
        used = used & vt
    names = list(maps)
    S = torch.stack([E.top_q(maps[n], q) for n in names])
    rec = {"geo": dict(zip(names, auroc_batch(S[:, geo_m], labels[geo_m]).tolist())),
           "nongeo": dict(zip(names, auroc_batch(S[:, non_m], labels[non_m]).tolist())),
           "used_frac": float(used.float().mean())}
    mxy = torch.as_tensor(axy, device=test.device, dtype=torch.float32)
    disp, ratio, n_img = [], [], 0
    for i in good:
        if not hyps[i]:
            continue
        ax, inside, _ = hyps[i][0]
        sel = torch.as_tensor(inside, device=test.device) & used[i]
        if not sel.any():
            continue
        n_img += 1
        pxy = torch.as_tensor(ax, device=test.device, dtype=torch.float32)
        disp.append((pxy[sel] - mxy[m_agn[i][sel]]).abs().amax(-1).cpu().numpy())
        ratio.append((d_pos[i][sel] / d_agn[i][sel].clamp_min(1e-6)).cpu().numpy())
    if disp:
        dsp, rat = np.concatenate(disp), np.concatenate(ratio)
        rec["mechanism_normals"] = {"n_images": n_img, "n_patches": int(dsp.size),
                                    "frac_agn_nn_beyond_w": float(np.mean(dsp > w)),
                                    "median_disp_tokens": float(np.median(dsp)),
                                    "frac_dpos_over_dagn_gt_2": float(np.mean(rat > 2))}
    else:
        rec["mechanism_normals"] = {"n_images": 0}
    rec["normal_image_score_mean"] = {n: float(S[k][torch.as_tensor(labels == 0, device=S.device)].mean())
                                      for k, n in enumerate(names)}
    return rec


@torch.inference_mode()
def unit(ext, ds, cat, seed, cfg):
    L, tau, rho, w, q = str(cfg["L"]), cfg["tau"], cfg["rho"], int(cfg["w"]), cfg["q"]
    layers = {L: E.LAYER_SETS_12[L]}
    imgs, _, labels, types = proxy_data(ds, cat, seed)
    types = np.array(types)
    geo_m = np.array([t == "good" or t.startswith("geo_") for t in types])
    non_m = np.array([t == "good" or t.startswith("nongeo_") for t in types])
    good = np.where(types == "good")[0]
    res = [E.resize_rgb(i) for i in imgs]
    rng = np.random.default_rng(zlib.crc32(f"oracle|{ds}|{cat}|{seed}".encode()))
    warped, T_R = zip(*[known_warp(r, rng) for r in res])
    tok = E.extract(ext, res, layers)[L]
    tok_w = E.extract(ext, list(warped), layers)[L]
    sup = E.prepare_supports(ext, supports(ds, cat, seed, max(SHOTS)), layers)
    N, h, w_, C = tok.shape
    xy = pc.grid_xy(h, w_)
    test, test_w = tok.reshape(N, h * w_, C), tok_w.reshape(N, h * w_, C)
    # tokens of a warped image whose receptive field lies fully inside the original image (1-token margin)
    valid = np.stack([(s[:, 0] >= 0.5) & (s[:, 0] <= w_ - 1.5) & (s[:, 1] >= 0.5) & (s[:, 1] <= h - 1.5)
                      for s in (geo.apply(T, xy) for T in T_R)])
    out = {}
    for K in SHOTS:
        ctx = E.build_context(sup, tok, K, L, [tau], ds, cat, seed)
        ctx_w = E.build_context(sup, tok_w, K, L, [tau], ds, cat, seed)
        axy, rel, frame, A, frames = E.memory_layout(ctx, tau, rho)
        fgm = fit_foreground([t.float().cpu().numpy() for t in sup.native[L][:K]])
        fgs = []
        for t in tok:
            f, ok = foreground_mask(fgm, t.float().cpu().numpy())
            fgs.append(f.ravel() if ok and f.sum() >= 2 else np.ones(h * w_, bool))
        hyp_est = [E.test_hyp_xy(ctx, ctx.test_hyps[tau][i], A, frames, rho) for i in range(N)]
        hyp_kpest = [E.test_hyp_xy(ctx_w, ctx_w.test_hyps[tau][i], A, frames, rho) for i in range(N)]
        hyp_bf, hyp_kpor, err = [], [], []
        for i in range(N):
            T = bestfit_T(test[i], fgs[i], ctx, axy, rel, frame, w, seed + i)
            if T is None:
                hyp_bf.append([]); hyp_kpor.append([])
                continue
            ax = geo.apply(T, xy)
            hyp_bf.append([(ax, in_grid(ax, h, w_), 0)])
            src = geo.apply(T_R[i], xy)                    # warped grid -> original grid
            To = T @ T_R[i]
            axo = geo.apply(To, xy)
            inside = in_grid(axo, h, w_) & in_grid(src, h, w_)
            hyp_kpor.append([(axo, inside, 0)])
            if types[i] == "good" and hyp_kpest[i] and inside.any():
                err.append(min(float(np.median(np.linalg.norm(a[inside] - axo[inside], axis=1)))
                               for a, _, _ in hyp_kpest[i]))
        rec = {"est": score_set(test, ctx, axy, rel, frame, hyp_est, w, q, labels, geo_m, non_m, good),
               "bestfit": score_set(test, ctx, axy, rel, frame, hyp_bf, w, q, labels, geo_m, non_m, good),
               "kp_est": score_set(test_w, ctx, axy, rel, frame, hyp_kpest, w, q, labels, geo_m, non_m, good, valid),
               "kp_oracle": score_set(test_w, ctx, axy, rel, frame, hyp_kpor, w, q, labels, geo_m, non_m, good, valid),
               "kp_est_vs_oracle_median_token_error": float(np.median(err)) if err else None,
               "kp_n_normals_with_estimate": len(err)}
        out[str(K)] = rec
    return out


MODES = ("est", "bestfit", "kp_est", "kp_oracle")


def summarize(cells):
    summ = {}
    for ds, cats in G.items():
        for K in SHOTS:
            keys = [f"{ds}|{c}|{s}" for c in cats for s in SEEDS if f"{ds}|{c}|{s}" in cells]
            row = {"n_units": len(keys)}
            for mode in MODES:
                r = {}
                for part in ("geo", "nongeo"):
                    vals = {v: [cells[k][str(K)][mode][part][v] for k in keys] for v in ["a"] + [f"c{g}" for g in GAMMAS]}
                    r[part] = {v: float(np.mean(x)) for v, x in vals.items()}
                    r[part + "_delta_c1.0_minus_a_points"] = float(100 * np.mean(np.subtract(vals["c1.0"], vals["a"])))
                ms = [cells[k][str(K)][mode]["mechanism_normals"] for k in keys
                      if cells[k][str(K)][mode]["mechanism_normals"].get("n_images", 0) > 0]
                if ms:
                    wts = np.array([m["n_patches"] for m in ms], float)
                    r["mechanism_normals"] = {f: float(np.average([m[f] for m in ms], weights=wts))
                                              for f in ("frac_agn_nn_beyond_w", "median_disp_tokens",
                                                        "frac_dpos_over_dagn_gt_2")}
                r["used_frac"] = float(np.mean([cells[k][str(K)][mode]["used_frac"] for k in keys]))
                row[mode] = r
            errs = [cells[k][str(K)]["kp_est_vs_oracle_median_token_error"] for k in keys
                    if cells[k][str(K)]["kp_est_vs_oracle_median_token_error"] is not None]
            row["kp_est_vs_oracle_median_token_error"] = float(np.median(errs)) if errs else None
            summ[f"{ds}_k{K}"] = row
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("p3_oracle_alignment", run_log=LOGS / "runs" / "p3_oracle_alignment.log")
    state = ResumableState(CHECKPOINTS / "p3_oracle_alignment.state.json", resume=args.auto_resume)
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
    res = {"status": "EXPLORATORY (accepted proposal P3-3; post NO-GO; not part of any confirmatory hypothesis)",
           "modes": {"est": "pipeline top-2 hypotheses", "bestfit": "oracle-favourable best-fit similarity transform",
                     "kp_est": "pipeline on known-pose warped images", "kp_oracle": "exact alignment of warped images "
                     "relative to the bestfit transform of the unwarped image"},
           "scoring": "uncalibrated; a = position-agnostic; c<g> = max(s_agn, g * s_pos)",
           "known_pose": {"rotation_deg": ROT_RANGE, "shift_fraction": SHIFT_FRAC},
           "selected_configs": cfgs, "summary": summarize(cells), "environment": environment_fingerprint(),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(OUT, res)
    log.info("oracle alignment written")


if __name__ == "__main__":
    main()
