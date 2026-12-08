"""Final-evaluation entry point for E1 (plan v5, Section 11.5): the P2 + P1 variants on the locked test sets.

E1 is exploratory. It gives real-data evidence for the pre-registered negative result of Phase 3 and makes no
confirmatory claim. Configurations are the ones hashed on 2026-12-05 (``selected_configs.phase3_v1`` in
logs/system/frozen_plans.json); the hash is re-checked before use.

Variants (plan Section 6.2; engine of amendment v4):
* ``a``      position-agnostic kNN (uncalibrated);
* ``c_g1`` / ``c_gsel``  aligned position-aware fusion, uncalibrated, at gamma = 1 and at the selected gamma;
* ``d``      region calibration (P1) on the position-agnostic score;
* ``e_g1`` / ``e_gsel``  full model (fusion + calibration) at gamma = 1 and at the selected gamma.
Variant (b) (alignment with a position-agnostic score) is identical to (a) in this engine by construction, because
the position-agnostic distance does not depend on the alignment; it is reported as such and not recomputed.

Configuration per dataset: MVTec AD uses the configuration selected on the VisA proxy, VisA the one selected on the
MVTec AD proxy, and MPDD (on which nothing was selected) is evaluated with both, reported separately.

Outputs: outputs/results/phase4/e1/<config>/<dataset>/k<K>/seed<seed>/<category>.json (atomic).
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter

import numpy as np
import torch
import yaml
from PIL import Image

from ..backbones.dinov2 import DINOv2Extractor
from ..data.splits import load_split
from ..metrics.evaluate import evaluate_category, patch_map_to_pixels
from ..models import engine as E
from ..utils.atomic_io import atomic_write_json, read_json
from ..utils.checkpoint import ResumableState
from ..utils.paths import CHECKPOINTS, CONFIGS, LOGS, RESULTS
from ..utils.seeding import environment_fingerprint, seed_everything
from .baseline_runner import load_rgb, load_test_category

E1 = RESULTS / "phase4" / "e1"
CONFIG_FOR = {"mvtec_ad": ("mvtec_ad",), "visa": ("visa",), "mpdd": ("mvtec_ad", "visa")}
VARIANTS = ("a", "c_g1", "c_gsel", "d", "e_g1", "e_gsel")


def load_selected(name: str) -> dict:
    path = CONFIGS / "experiments" / "selected" / f"{name}.yaml"
    text = path.read_text(encoding="utf-8")
    frozen = read_json(LOGS / "system" / "frozen_plans.json")["selected_configs"]["phase3_v1"]["files"][name]
    if hashlib.sha256(text.encode()).hexdigest() != frozen["sha256"]:
        raise RuntimeError(f"{path} does not match its frozen hash")
    return yaml.safe_load(text)["config"]


def resized_test(images: list[np.ndarray]) -> tuple[list[np.ndarray], bool]:
    """Engine resize; images of a category whose resized shape differs from the modal one are first resized to
    the modal native size (flagged in the output)."""
    res = [E.resize_rgb(i) for i in images]
    modal = Counter(r.shape for r in res).most_common(1)[0][0]
    if all(r.shape == modal for r in res):
        return res, False
    nat = Counter(i.shape[:2] for i, r in zip(images, res) if r.shape == modal).most_common(1)[0][0]
    out = [r if r.shape == modal else E.resize_rgb(np.asarray(Image.fromarray(i).resize((nat[1], nat[0]), Image.BICUBIC)))
           for i, r in zip(images, res)]
    return out, True


@torch.inference_mode()
def variant_scores(tok, sup, K, ds, cat, seed, cfg) -> tuple[dict, tuple[int, int], float]:
    L, tau, rho, w = cfg["L"], cfg["tau"], cfg["rho"], cfg["w"]
    ctx = E.build_context(sup, tok, K, L, [tau], ds, cat, seed)
    N, h, w_, C = tok.shape
    test = tok.reshape(N, h * w_, C)
    sigma = torch.as_tensor(E.sigma_for(ctx, cfg["k_sigma"], cfg["r"]), device=test.device, dtype=torch.float32)
    axy, rel, frame, A, frames = E.memory_layout(ctx, tau, rho)
    per = [E.distances(test[i], ctx, axy, rel, frame, E.test_hyp_xy(ctx, ctx.test_hyps[tau][i], A, frames, rho), [w])
           for i in range(N)]
    d_agn = torch.stack([p["d_agn"] for p in per])
    m_agn = torch.stack([p["m_agn"] for p in per])
    d_pos = torch.stack([p[w][0] for p in per])
    m_pos = torch.stack([p[w][1] for p in per])
    used = torch.stack([p[w][2] for p in per])
    g = cfg["gamma"]
    out = {"a": d_agn,
           "c_g1": E.fuse(d_agn, m_agn, d_pos, m_pos, used, None, 1.0),
           "c_gsel": E.fuse(d_agn, m_agn, d_pos, m_pos, used, None, g),
           "d": E.fuse(d_agn, m_agn, d_pos, m_pos, torch.zeros_like(used), sigma, 1.0),
           "e_g1": E.fuse(d_agn, m_agn, d_pos, m_pos, used, sigma, 1.0),
           "e_gsel": E.fuse(d_agn, m_agn, d_pos, m_pos, used, sigma, g)}
    return out, (h, w_), float(used.float().mean())


def run(datasets, shots, seeds, auto_resume: bool, log, categories=None) -> None:
    state = ResumableState(CHECKPOINTS / "phase4_e1.state.json", resume=auto_resume, meta={"variants": list(VARIANTS)})
    ext = DINOv2Extractor("vitb14", layers=(11,), device="cuda", half=True)
    cfgs = {n: load_selected(n) for n in ("mvtec_ad", "visa")}
    for ds in datasets:
        cats = [c for c in load_split(ds, 1, seeds[0])["categories"] if not categories or c in categories]
        for cat in cats:
            for cname in CONFIG_FOR[ds]:
                todo = [(k, s) for s in seeds for k in shots if not state.is_done(f"{cname}|{ds}|{cat}|{k}|{s}")]
                if not todo:
                    continue
                cfg = cfgs[cname]
                t0 = time.perf_counter()
                test = load_test_category(ds, cat)
                res, resized_flag = resized_test(test["images"])
                tok = E.extract(ext, res, {cfg["L"]: E.LAYER_SETS_12[cfg["L"]]})[cfg["L"]]
                log.info(f"E1 {cname}|{ds}/{cat}: {len(res)} test images in {time.perf_counter() - t0:.0f} s; "
                         f"{len(todo)} units pending")
                sup_seed = None
                for k, s in todo:
                    seed_everything(s)
                    if sup_seed != s:
                        paths = load_split(ds, max(shots), s)["categories"][cat]["support"]
                        assert paths[:1] == load_split(ds, 1, s)["categories"][cat]["support"], "nested supports expected"
                        sup = E.prepare_supports(ext, [load_rgb(p) for p in paths], {cfg["L"]: E.LAYER_SETS_12[cfg["L"]]})
                        sup_seed = s
                    t1 = time.perf_counter()
                    sc, hw, used_frac = variant_scores(tok, sup, k, ds, cat, s, cfg)
                    t_score = time.perf_counter() - t1
                    met = {}
                    for v in VARIANTS:
                        img = E.top_q(sc[v], cfg["q"]).cpu().numpy()
                        maps = [patch_map_to_pixels(m.reshape(hw).float().cpu().numpy(), msk.shape)
                                for m, msk in zip(sc[v], test["masks"])]
                        met[v] = evaluate_category(test["labels"], img, test["masks"], maps, test["defect_types"])
                    atomic_write_json(E1 / cname / ds / f"k{k}" / f"seed{s}" / f"{cat}.json", {
                        "dataset": ds, "category": cat, "k": k, "seed": s, "config_name": cname, "config": cfg,
                        "variant_b": "identical to a by construction", "variants": met, "pos_used_frac": used_frac,
                        "resized_to_modal_shape": resized_flag, "score_seconds": t_score,
                        "environment": environment_fingerprint(),
                        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                    state.mark_done(f"{cname}|{ds}|{cat}|{k}|{s}",
                                    info={v: met[v]["image_auroc"] for v in ("a", "c_gsel", "e_gsel")})
                log.info(f"E1 {cname}|{ds}/{cat} done; last {state.info(f'{cname}|{ds}|{cat}|{todo[-1][0]}|{todo[-1][1]}')}")
                del test, tok, res
                torch.cuda.empty_cache()
