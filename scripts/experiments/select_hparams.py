"""Phase 3, task 3.2: hyper-parameter selection of the proposed method on synthetic proxy v2.0 (plan Section 3,
amendments v3 and v4). Reads only support images and val_normal-derived proxy images; no test split is read.

Selection objective (plan Section 3): mean of I-AUROC and AUPRO@0.3 on the proxy, averaged over categories,
seeds and K in {1, 4}, for the full model (e). Cross-dataset rule: the configuration reported on MVTec AD is the one
that maximizes the objective on the VisA proxy, and vice versa. Ties within 0.1 points are broken toward the
simpler setting: smaller w, then smaller k_sigma, then gamma = 1.0, then L with the fewest blocks.

Computation (declared here before the screening stage was run):
  stage "screen": every grid configuration is scored per (dataset, category, seed, K) with exact I-AUROC and the
                  reduced-resolution screening AUPRO of fsiad.metrics.screening (shorter side 128 px);
  stage "select": the 20 best configurations per dataset by screened objective are re-evaluated with the exact
                  metric suite (fsiad.metrics.core, native resolution); the choice uses only exact values. The
                  selected configurations are written to configs/experiments/selected/<dataset>.yaml and hashed
                  into logs/system/frozen_plans.json before any test evaluation of the proposed method.

Usage:
  python scripts/experiments/select_hparams.py --stage screen --auto-resume
  python scripts/experiments/select_hparams.py --stage select --auto-resume
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml

from fsiad.backbones.dinov2 import DINOv2Extractor
from fsiad.data.splits import load_split
from fsiad.metrics.core import aupro, image_metrics
from fsiad.metrics.evaluate import patch_map_to_pixels
from fsiad.metrics.screening import auroc_batch, prepare_targets, screen_aupro
from fsiad.models import engine as E
from fsiad.synthetic.proxy import load_recipe, materialize
from fsiad.utils.atomic_io import atomic_write_bytes, atomic_write_json, atomic_write_text, read_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, CONFIGS, LOGS, RESULTS
from fsiad.utils.seeding import environment_fingerprint, seed_everything

PROXY_VERSION, PROXY_SCALE = "2.0", 0.4445
DATASETS = ("mvtec_ad", "visa")
SEEDS = (42, 123, 456, 789, 2026)
SHOTS = (1, 4)
GRID = {"L": ["12", "9-12", "6-12"], "tau": [0.3, 0.5, 0.7], "rho": [0.05, 0.10, 0.20], "w": [1, 2, 3, 4],
        "gamma": [0.5, 0.75, 1.0], "k_sigma": [1, 3, 5], "r": [1, 2, 3], "q": [0.5, 1.0, 2.0]}
AXES = list(GRID)
OUT = RESULTS / "hparam_selection"
TOP_N = 20
TIE = 0.001          # 0.1 points on the [0, 1] scale
BACKBONE = "vitb14"


def proxy_data(ds, cat, seed):
    r = load_recipe(ds, cat, seed, PROXY_VERSION, PROXY_SCALE)
    imgs, masks, labels, types = [], [], [], []
    for it in r["normals"] + r["anomalies"]:
        im, m = materialize(it)
        imgs.append(im)
        masks.append(m)
        labels.append(int(it["label"]))
        types.append("good" if it["label"] == 0 else ("geo_" if it.get("geometric") else "nongeo_") + it["type"])
    return imgs, masks, np.array(labels), types


def supports(ds, cat, seed, kmax):
    sup = load_split(ds, kmax, seed)["categories"][cat]["support"]
    s1 = load_split(ds, 1, seed)["categories"][cat]["support"]
    assert sup[:1] == s1, "nested supports expected"
    from fsiad.evaluation.baseline_runner import load_rgb
    return [load_rgb(p) for p in sup]


def unit_tensors(ext, ds, cat, seed, kmax):
    imgs, masks, labels, types = proxy_data(ds, cat, seed)
    res = [E.resize_rgb(i) for i in imgs]
    tok = E.extract(ext, res, E.LAYER_SETS_12)
    sup = E.prepare_supports(ext, supports(ds, cat, seed, kmax), E.LAYER_SETS_12)
    return tok, sup, masks, labels, types


def iterate_scores(tok, sup, K, L, ds, cat, seed, taus, rhos, ws, gammas, kss, rs, calibrate=True, variants=False):
    """Yield (tau, rho, w, fused (G, KS, R, N, P) tensor, extras) for one (K, L)."""
    ctx = E.build_context(sup, tok[L], K, L, taus, ds, cat, seed)
    N, h, w_, C = tok[L].shape
    test = tok[L].reshape(N, h * w_, C)
    sig = {}
    for ks in kss:
        for r in rs:
            sig[(ks, r)] = torch.as_tensor(E.sigma_for(ctx, ks, r), device=test.device, dtype=torch.float32)
            if K >= 2:                       # r is unused for K >= 2 (other-image neighbours)
                for r2 in rs:
                    sig[(ks, r2)] = sig[(ks, r)]
                break
    for tau in taus:
        for rho in rhos:
            axy, rel, frame, A, frames = E.memory_layout(ctx, tau, rho)
            per = [E.distances(test[i], ctx, axy, rel, frame,
                               E.test_hyp_xy(ctx, ctx.test_hyps[tau][i], A, frames, rho), ws) for i in range(N)]
            d_agn = torch.stack([p["d_agn"] for p in per])
            m_agn = torch.stack([p["m_agn"] for p in per])
            for w in ws:
                d_pos = torch.stack([p[w][0] for p in per])
                m_pos = torch.stack([p[w][1] for p in per])
                used = torch.stack([p[w][2] for p in per])
                fused = torch.stack([torch.stack([torch.stack([
                    E.fuse(d_agn, m_agn, d_pos, m_pos, used, sig[(ks, r)] if calibrate else None, g)
                    for r in rs]) for ks in kss]) for g in gammas])
                extra = None
                if variants:
                    extra = {"a": d_agn, "c": {g: E.fuse(d_agn, m_agn, d_pos, m_pos, used, None, g) for g in gammas},
                             "used_frac": float(used.float().mean())}
                yield tau, rho, w, fused, (h, w_), extra


def screen(args, log):
    state = ResumableState(CHECKPOINTS / f"hparam_screen_{'_'.join(args.datasets)}.state.json", resume=args.auto_resume,
                           meta={"proxy": [PROXY_VERSION, PROXY_SCALE], "grid": GRID})
    ext = DINOv2Extractor(BACKBONE, layers=(11,), device="cuda", half=True)
    G = GRID
    for ds in args.datasets:
        cats = list(load_split(ds, 1, 42)["categories"])
        for cat in cats:
            for seed in SEEDS:
                key = f"{ds}|{cat}|{seed}"
                if state.is_done(key) or (args.auto_resume and (OUT / "screen" / ds / cat / f"seed{seed}.npz").exists()):
                    continue
                t0 = time.perf_counter()
                seed_everything(seed)
                tok, sup, masks, labels, _ = unit_tensors(ext, ds, cat, seed, max(SHOTS))
                tg = prepare_targets(masks)
                arrays = {}
                for K in SHOTS:
                    ia = np.full([len(G[a]) for a in AXES], np.nan, np.float32)
                    au = np.full([len(G[a]) for a in AXES[:-1]], np.nan, np.float32)
                    for li, L in enumerate(G["L"]):
                        for tau, rho, w, fused, hw, _ in iterate_scores(tok, sup, K, L, ds, cat, seed, G["tau"], G["rho"],
                                                                        G["w"], G["gamma"], G["k_sigma"], G["r"]):
                            ti, ri, wi = G["tau"].index(tau), G["rho"].index(rho), G["w"].index(w)
                            Gn, KS, R, N, P = fused.shape
                            sc = torch.stack([E.top_q(fused, q) for q in G["q"]], -1)          # (G, KS, R, N, Q)
                            sc = sc.permute(0, 1, 2, 4, 3).reshape(-1, N)
                            ia[li, ti, ri, wi] = auroc_batch(sc, labels).reshape(Gn, KS, R, len(G["q"]))
                            au[li, ti, ri, wi] = screen_aupro(fused.reshape(-1, N, *hw), tg).reshape(Gn, KS, R)
                    arrays[f"iauroc_k{K}"], arrays[f"aupro_k{K}"] = ia, au
                buf = io.BytesIO()
                np.savez_compressed(buf, **arrays)
                atomic_write_bytes(OUT / "screen" / ds / cat / f"seed{seed}.npz", buf.getvalue())
                state.mark_done(key, {"seconds": time.perf_counter() - t0})
                log.info(f"screen {key} done in {time.perf_counter() - t0:.1f}s")
                torch.cuda.empty_cache()


def screened_objective(ds):
    cats = list(load_split(ds, 1, 42)["categories"])
    tot, n = None, 0
    for cat in cats:
        for seed in SEEDS:
            z = np.load(OUT / "screen" / ds / cat / f"seed{seed}.npz")
            for K in SHOTS:
                v = 0.5 * (z[f"iauroc_k{K}"] + z[f"aupro_k{K}"][..., None])
                tot = v if tot is None else tot + v
                n += 1
    return tot / n


def cfg_of(idx):
    return {a: GRID[a][i] for a, i in zip(AXES, idx)}


def exact_objective(ext, ds, configs, log, state):
    """Exact objective (fsiad.metrics.core at native resolution) of each configuration on the dataset's proxy."""
    cats = list(load_split(ds, 1, 42)["categories"])
    acc = {i: [] for i in range(len(configs))}
    rec = read_json(OUT / f"exact_{ds}.json", {}) or {}
    for cat in cats:
        for seed in SEEDS:
            key = f"exact|{ds}|{cat}|{seed}"
            if state.is_done(key):
                for i, v in enumerate(rec[key]):
                    acc[i] += v
                continue
            seed_everything(seed)
            tok, sup, masks, labels, _ = unit_tensors(ext, ds, cat, seed, max(SHOTS))
            vals = [[] for _ in configs]
            for K in SHOTS:
                groups = {}
                for i, c in enumerate(configs):
                    groups.setdefault(c["L"], []).append(i)
                for L, idxs in groups.items():
                    want = {(configs[i]["tau"], configs[i]["rho"], configs[i]["w"]): [] for i in idxs}
                    for i in idxs:
                        want[(configs[i]["tau"], configs[i]["rho"], configs[i]["w"])].append(i)
                    taus = sorted({k[0] for k in want})
                    for tau, rho, w, fused, hw, _ in iterate_scores(tok, sup, K, L, ds, cat, seed, taus, GRID["rho"],
                                                                    GRID["w"], GRID["gamma"], GRID["k_sigma"], GRID["r"]):
                        for i in want.get((tau, rho, w), []):
                            c = configs[i]
                            f = fused[GRID["gamma"].index(c["gamma"]), GRID["k_sigma"].index(c["k_sigma"]),
                                      GRID["r"].index(c["r"])]
                            s = E.top_q(f, c["q"]).cpu().numpy()
                            maps = [patch_map_to_pixels(m.reshape(hw).cpu().numpy(), mk.shape) for m, mk in zip(f, masks)]
                            obj = 0.5 * (image_metrics(labels, s)["image_auroc"] + aupro(masks, maps))
                            vals[i].append(float(obj))
            rec[key] = vals
            atomic_write_json(OUT / f"exact_{ds}.json", rec)
            state.mark_done(key)
            for i, v in enumerate(vals):
                acc[i] += v
            log.info(f"{key} done")
    return [float(np.mean(acc[i])) for i in range(len(configs))]


def simplicity_key(c):
    return (c["w"], c["k_sigma"], 0 if c["gamma"] == 1.0 else 1, len(E.LAYER_SETS_12[c["L"]]))


def select(args, log):
    state = ResumableState(CHECKPOINTS / "hparam_select.state.json", resume=args.auto_resume, meta={"top_n": TOP_N})
    ext = DINOv2Extractor(BACKBONE, layers=(11,), device="cuda", half=True)
    best_on = {}
    report = {"proxy": {"version": PROXY_VERSION, "scale": PROXY_SCALE}, "grid": GRID, "backbone": BACKBONE,
              "resolution": E.RESOLUTION, "objective": "mean(I-AUROC, AUPRO@0.3) over categories, seeds, K in {1,4}",
              "datasets": {}}
    for ds in DATASETS:
        obj = screened_objective(ds)
        flat = np.argsort(-np.nan_to_num(obj, nan=-1).ravel())[:TOP_N]
        idxs = [np.unravel_index(f, obj.shape) for f in flat]
        configs = [cfg_of(i) for i in idxs]
        exact = exact_objective(ext, ds, configs, log, state)
        top = max(exact)
        near = [i for i, v in enumerate(exact) if v >= top - TIE]
        win = min(near, key=lambda i: (simplicity_key(configs[i]), -exact[i]))
        best_on[ds] = configs[win]
        report["datasets"][ds] = {"screened": [{"config": c, "screened_objective": float(obj[i])}
                                               for c, i in zip(configs, idxs)],
                                  "exact_objective": exact, "best_exact": top, "within_tie": near,
                                  "chosen_index": win, "chosen": configs[win]}
        log.info(f"best on {ds} proxy: {configs[win]} exact={exact[win]:.4f} (max {top:.4f})")
    sel = {"mvtec_ad": ("visa", best_on["visa"]), "visa": ("mvtec_ad", best_on["mvtec_ad"])}
    hashes = {}
    for target, (src, cfg) in sel.items():
        doc = {"method": "proposed_p2p1", "target_dataset": target, "selected_on_proxy_of": src,
               "proxy": {"version": PROXY_VERSION, "scale": PROXY_SCALE}, "backbone": f"dinov2_{BACKBONE}",
               "resolution": E.RESOLUTION, "config": cfg,
               "fixed": {"sigma_G": 4, "eps": 1e-6, "ransac_delta": 1.5, "m_max": 2000, "scale_range": [0.8, 1.25],
                         "n_min": 4, "clip_percentiles": [5, 95], "n_hypotheses": 2, "c8_offline_support_rotation": True},
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        text = yaml.safe_dump(doc, sort_keys=False)
        path = CONFIGS / "experiments" / "selected" / f"{target}.yaml"
        atomic_write_text(path, text)
        hashes[target] = {"path": f"configs/experiments/selected/{target}.yaml",
                          "sha256": hashlib.sha256(text.encode()).hexdigest()}
    fp = LOGS / "system" / "frozen_plans.json"
    frozen = read_json(fp)
    frozen.setdefault("selected_configs", {})["phase3_v1"] = {
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": hashes,
        "note": "hashed before any test-set evaluation of the proposed method (plan Section 3)"}
    atomic_write_json(fp, frozen)
    report["selected"] = {t: {"selected_on": s, "config": c} for t, (s, c) in sel.items()}
    report["hashes"] = hashes
    report["environment"] = environment_fingerprint()
    atomic_write_json(OUT / "selection.json", report)
    log.info(f"selected configs written and hashed: {hashes}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["screen", "select"], required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("select_hparams", run_log=LOGS / "runs" / f"select_hparams_{args.stage}_{'_'.join(args.datasets)}.log")
    screen(args, log) if args.stage == "screen" else select(args, log)


if __name__ == "__main__":
    main()
