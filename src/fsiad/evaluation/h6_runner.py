"""Final-evaluation entry point for H6 (plan v6, Section 12): the unchanged primary system on MVTec AD 2.

For every (K, seed, category) the raw image scores of three fixed image sets and the image-level support normalizer are
written to outputs/results/h6/units/. The image sets, the manifest and the transferred thresholds were hashed into
logs/system/frozen_plans.json ("h6_inputs") before this module scored any image; ``run`` refuses to start if a hash differs.

``CoarsePrimary`` is the primary system of Phase 4 without the fine view of foveation, which H6 does not use.
``reproduction_gate`` shows that it gives the same image scores and normalizers as the stored Phase 4 files.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from ..baselines.anomalydino import ROTATIONS, rotate_image
from ..baselines.base import mean_top1p, nn_min_cosine_distance
from ..data.datasets import LockedTestSet
from ..data.splits import file_sha256, load_split
from ..models.foveated import FoveatedPrimary, robust
from ..utils.atomic_io import atomic_write_json, read_json
from ..utils.checkpoint import ResumableState
from ..utils.paths import CHECKPOINTS, FROZEN_PLANS, PROJECT_ROOT, RESULTS
from ..utils.seeding import environment_fingerprint, seed_everything
from .baseline_runner import MANIFESTS, load_rgb

DATASET = "mvtec_ad_2"
H6 = RESULTS / "h6"
IMAGE_SETS = "data/splits/mvtec_ad_2/image_sets.json"
THRESHOLDS = "outputs/results/h6/thresholds.json"
SET_NAMES = ("primary_normal", "lighting_shift_normal", "primary_anomalous")


class CoarsePrimary(FoveatedPrimary):
    def __init__(self, dataset: str, half: bool = True, device: str = "cuda"):
        super().__init__(dataset, half=half, device=device, with_672=False)

    @torch.inference_mode()
    def fit_image(self, supports: list[np.ndarray], category: str) -> tuple[float, float]:
        """Build the coarse memory and return the image-level normalizer (median, IQR), as in FoveatedPrimary."""
        rot, plain = [], []
        for img in supports:
            toks = [self.coarse_tokens(rotate_image(img, a) if a else img, category, use_mask=False) for a in ROTATIONS]
            rot.append(torch.cat([t[0] for t in toks]))
            plain.append((toks[0][0], toks[0][1], self.coarse_tokens(img, category)[2]))
        self.coarse.memory = torch.cat(rot)
        refs = []
        if len(supports) >= 2:
            for j, (tok, _, mask) in enumerate(plain):
                d = nn_min_cosine_distance(tok, torch.cat([rot[i] for i in range(len(rot)) if i != j])).cpu().numpy()
                d[~mask] = 0.0
                refs.append(mean_top1p(d))
        else:
            tok, (h, w), mask = plain[0]
            yy, xx = np.divmod(np.arange(h * w), w)
            block = (yy >= h // 2).astype(int) * 2 + (xx >= w // 2).astype(int)
            for b in range(4):
                sel = torch.from_numpy(block == b).to(tok.device)
                d = nn_min_cosine_distance(tok[sel], tok[~sel]).cpu().numpy()
                d[~mask[block == b]] = 0.0
                refs.append(mean_top1p(d))
        return robust(np.asarray(refs))

    def image_scores(self, reps) -> list[float]:
        return [float(mean_top1p(self.coarse_scores(tok.to(self.device), mask))) for tok, _, mask in reps]


def verify_inputs() -> dict:
    rec = (read_json(FROZEN_PLANS) or {}).get("h6_inputs")
    if not rec:
        raise PermissionError("H6 inputs are not frozen; run scripts/experiments/freeze_h6_inputs.py first")
    for path, digest in rec["files"].items():
        if file_sha256(PROJECT_ROOT / path) != digest:
            raise PermissionError(f"H6 input changed after the freeze: {path}")
    return rec


def _prepare(sys_: CoarsePrimary, ds: str, cat: str, wanted: set[str] | None) -> dict:
    ts = LockedTestSet(MANIFESTS[ds], cat, i_am_final_evaluation=True)
    reps = {}
    for r in ts.rows:
        if wanted is None or r.image in wanted:
            tok, grid, mask = sys_.coarse_tokens(load_rgb(r.image), cat)
            reps[r.image] = (tok.cpu(), grid, mask)
    return reps


def reproduction_gate(units: list[tuple[str, str, int, int]], log) -> dict:
    """Compare image scores and normalizers with outputs/results/phase4/p4_scores for (dataset, category, K, seed) units."""
    sys_, rows = CoarsePrimary(units[0][0]), {}
    for ds, cat, k, seed in units:
        sys_.set_dataset(ds)
        ref = json.loads((RESULTS / "phase4" / "p4_scores" / ds / f"k{k}" / f"seed{seed}" / f"{cat}.json").read_text("utf-8"))
        seed_everything(seed)
        norm = sys_.fit_image([load_rgb(p) for p in load_split(ds, k, seed)["categories"][cat]["support"]], cat)
        s = np.array(sys_.image_scores(_prepare(sys_, ds, cat, None).values()))
        rows[f"{ds}|{cat}|k{k}|s{seed}"] = {
            "max_abs_score_diff": float(np.abs(s - np.array(ref["test_image_scores_raw"])).max()),
            "max_abs_normalizer_diff": float(np.abs(np.array(norm) - np.array(ref["normalizers"]["image"])).max())}
        log.info(f"H6 reproduction gate {ds}/{cat} K={k} seed={seed}: {rows[f'{ds}|{cat}|k{k}|s{seed}']}")
    ok = all(v <= 1e-6 for r in rows.values() for v in r.values())
    return {"tolerance": 1e-6, "passed": bool(ok), "units": rows}


def unit_path(k: int, seed: int, cat: str):
    return H6 / "units" / f"k{k}" / f"seed{seed}" / f"{cat}.json"


def run(shots, seeds, auto_resume: bool, log) -> None:
    frozen = verify_inputs()
    if not (read_json(H6 / "reproduction_gate.json") or {}).get("passed"):
        raise PermissionError("the reproduction gate has not passed")
    sets = read_json(PROJECT_ROOT / IMAGE_SETS)["categories"]
    state = ResumableState(CHECKPOINTS / "h6.state.json", resume=auto_resume, meta={"inputs": frozen["files"]})
    sys_ = CoarsePrimary(DATASET)
    for cat in sorted(sets):
        todo = [(k, s) for s in seeds for k in shots if not state.is_done(f"{cat}|{k}|{s}")]
        if not todo:
            continue
        torch.cuda.reset_peak_memory_stats()
        reps = _prepare(sys_, DATASET, cat, {p for n in SET_NAMES for p in sets[cat][n]})
        for k, s in todo:
            seed_everything(s)
            norm = sys_.fit_image([load_rgb(p) for p in load_split(DATASET, k, s)["categories"][cat]["support"]], cat)
            scores = {n: sys_.image_scores([reps[p] for p in sets[cat][n]]) for n in SET_NAMES}
            atomic_write_json(unit_path(k, s, cat), {
                "dataset": DATASET, "category": cat, "k": k, "seed": s, "system": sys_.coarse.config(),
                "image_normalizer": norm, "image_scores_raw": scores,
                "peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "environment": environment_fingerprint(),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            state.mark_done(f"{cat}|{k}|{s}")
        log.info(f"H6 {cat}: {len(reps)} images, {len(todo)} units done")
        del reps
        torch.cuda.empty_cache()
