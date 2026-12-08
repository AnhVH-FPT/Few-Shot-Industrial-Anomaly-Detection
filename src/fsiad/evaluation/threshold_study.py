"""Task 5.12: image scores of four detectors for the threshold study. EXPLORATORY: designed on 2026-12-07 after the verdicts of
H3' and H6 were known; every target dataset had been used before. It changes no verdict.

For every detector, dataset, category, seed and K in {2, 4, 8} one file holds
  ref        K leave-one-support-out scores: support image i scored by a model fitted on the other K - 1 supports;
  val        scores of the val_normal images (MVTec AD and VisA only: the two source datasets);
  normal     scores of normal test images;  anomalous  scores of anomalous test images.
K = 1 has no leave-one-out score and is left out; the spatial-block rule of the primary system is not detector-agnostic.

The model of each detector is a sum or a concatenation of per-image parts (memory tokens or second moments), so all models are
assembled from parts that are computed once. Parts of the first K supports equal those of the K-shot fit, because the splits are
nested and the random state is consumed in support order. ``gate`` compares this path with stored results.
For MVTec AD 2 the image sets are those of H6: primary_normal and primary_anomalous.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from ..baselines.anomalydino import ROTATIONS, AnomalyDINO, rotate_image
from ..baselines.patchcore import PatchCore
from ..baselines.subspacead import NO_AUG, SubspaceAD
from ..baselines.winclip import SCALES, WinCLIPPlus
from ..data.datasets import ValNormalSet
from ..data.splits import load_split
from ..utils.atomic_io import atomic_write_json, read_json
from ..utils.paths import PROJECT_ROOT, RESULTS
from ..utils.seeding import environment_fingerprint, seed_everything
from .baseline_runner import load_rgb, load_test_category
from .h6_runner import IMAGE_SETS

OUT = RESULTS / "threshold_study"
SHOTS, SEEDS = (2, 4, 8), (42, 123, 456, 789, 2026)
SOURCES, DATASETS = ("mvtec_ad", "visa"), ("mvtec_ad", "visa", "mpdd", "mvtec_ad_2")


class _Dino(AnomalyDINO):
    def __init__(self):
        super().__init__("vitb14", "agnostic", 448, gpu_mask=True)

    def parts(self, supports, category, seed):
        return [torch.cat([F.normalize(self._tokens(rotate_image(im, a) if a else im)[0], dim=-1) for a in ROTATIONS]).to(torch.float16)
                for im in supports]

    def assemble(self, parts):
        self.memory = torch.cat(parts)


class _PatchCore(PatchCore):
    def parts(self, supports, category, seed):
        return [self._embed(im)[0] for im in supports]

    def assemble(self, parts):
        self.memory = torch.cat(parts)


class _WinCLIP(WinCLIPPlus):
    def parts(self, supports, category, seed):
        return [self._encode(im) for im in supports]

    def assemble(self, parts):
        self.mem = {k: torch.cat([e[k] for e in parts]) for k in ["patch", *SCALES]}


class _Subspace(SubspaceAD):
    def parts(self, supports, category, seed):
        torch.manual_seed(seed)
        aug = T.RandomRotation(degrees=(0, 345)) if (self.aug_count > 0 and category not in NO_AUG) else None
        out = []
        for im in supports:
            pil = Image.fromarray(im)
            n, s1, s2 = 0, 0.0, 0.0
            for p in [pil] + ([aug(pil) for _ in range(self.aug_count)] if aug else []):
                x = self._tokens(np.asarray(p))[0]
                n, s1, s2 = n + x.shape[0], s1 + x.sum(0), s2 + x.T @ x
            out.append((n, s1, s2))
        return out

    def assemble(self, parts):
        n, s1, s2 = (sum(p[i] for p in parts) for i in range(3))
        mu = s1 / n
        evals, evecs = torch.linalg.eigh((s2 - n * torch.outer(mu, mu)) / (n - 1))
        evals, evecs = evals.flip(0), evecs.flip(1)
        cum = torch.cumsum(evals, 0) / evals.sum()
        k = int(torch.searchsorted(cum, torch.tensor([self.ev], dtype=cum.dtype, device=cum.device)).item()) + 1
        self.mu, self.comp, self.k = mu, evecs[:, :k].contiguous(), k


DETECTORS = {"anomalydino_vitb14_agnostic": _Dino, "patchcore_wrn50": _PatchCore, "winclip_plus": _WinCLIP, "subspacead_vitb14": _Subspace}


def unit_path(det: str, ds: str, k: int, seed: int, cat: str):
    return OUT / "units" / det / ds / f"k{k}" / f"seed{seed}" / f"{cat}.json"


def _test_images(ds: str, cat: str) -> tuple[list, list[int]]:
    if ds == "mvtec_ad_2":
        s = read_json(PROJECT_ROOT / IMAGE_SETS)["categories"][cat]
        paths = s["primary_normal"] + s["primary_anomalous"]
        return [load_rgb(p) for p in paths], [0] * len(s["primary_normal"]) + [1] * len(s["primary_anomalous"])
    t = load_test_category(ds, cat)
    return t["images"], [int(y) for y in t["labels"]]


@torch.inference_mode()
def run(det: str, datasets, auto_resume: bool, log) -> None:
    m = None
    for ds in datasets:
        for cat in load_split(ds, 2, SEEDS[0])["categories"]:
            todo = [s for s in SEEDS if not (auto_resume and all(unit_path(det, ds, k, s, cat).exists() for k in SHOTS))]
            if not todo:
                continue
            t0 = time.perf_counter()
            m = m or DETECTORS[det]()
            if hasattr(m, "dataset"):
                m.dataset = ds
            images, labels = _test_images(ds, cat)
            y = np.array(labels)
            rep = m.prepare_test(images, cat)
            del images
            for seed in todo:
                seed_everything(seed)
                paths = load_split(ds, 8, seed)["categories"][cat]["support"]
                for k in SHOTS:
                    if load_split(ds, k, seed)["categories"][cat]["support"] != paths[:k]:
                        raise RuntimeError("supports are not nested in order")
                sup = [load_rgb(p) for p in paths]
                srep, parts = m.prepare_test(sup, cat), m.parts(sup, cat, seed)
                vrep = m.prepare_test([load_rgb(p) for p in ValNormalSet(ds, cat, seed).images], cat) if ds in SOURCES else []
                for k in SHOTS:
                    ref = []
                    for i in range(k):
                        m.assemble([parts[j] for j in range(k) if j != i])
                        ref.append(float(m.score([srep[i]]).image_scores[0]))
                    m.assemble(parts[:k])
                    s = np.asarray(m.score(rep).image_scores, float)
                    v = np.asarray(m.score(vrep).image_scores, float) if vrep else np.array([])
                    atomic_write_json(unit_path(det, ds, k, seed, cat), {
                        "detector": det, "dataset": ds, "category": cat, "k": k, "seed": seed, "ref": ref, "val": v.tolist(),
                        "normal": s[y == 0].tolist(), "anomalous": s[y == 1].tolist()})
                del parts
            log.info(f"{det} {ds}/{cat}: {len(y)} images, {len(todo)} seeds, {time.perf_counter() - t0:.0f} s")
            del rep
            torch.cuda.empty_cache()
    atomic_write_json(OUT / f"environment_{det}.json", environment_fingerprint())


def gate() -> dict:
    """Largest differences to stored results: image scores and normalizers of the primary system (Phase 4, H6), and I-AUROC of
    every detector (Phase 2)."""
    from ..metrics.core import image_metrics
    from .baseline_runner import result_path
    from .h6_runner import unit_path as h6_path

    out = {}
    for det in DETECTORS:
        diff = {"image_auroc": [], "scores": [], "normalizer": []}
        for ds in DATASETS:
            for k in SHOTS:
                for s in SEEDS:
                    for cat in load_split(ds, 2, SEEDS[0])["categories"]:
                        u = read_json(unit_path(det, ds, k, s, cat))
                        if ds != "mvtec_ad_2":
                            y = [0] * len(u["normal"]) + [1] * len(u["anomalous"])
                            ref = read_json(result_path(det, ds, k, s, cat))["metrics"]["image_auroc"]
                            diff["image_auroc"].append(abs(image_metrics(y, u["normal"] + u["anomalous"])["image_auroc"] - ref))
                        if det.startswith("anomalydino"):
                            q = np.percentile(u["ref"], [25, 50, 75])
                            if ds == "mvtec_ad_2":
                                o = read_json(h6_path(k, s, cat))
                                old, nrm = o["image_scores_raw"]["primary_normal"], o["image_normalizer"]
                            else:
                                o = read_json(RESULTS / "phase4" / "p4_scores" / ds / f"k{k}" / f"seed{s}" / f"{cat}.json")
                                old = [x for x, y_ in zip(o["test_image_scores_raw"], o["test_labels"]) if y_ == 0]
                                nrm = o["normalizers"]["image"]
                            diff["scores"].append(float(np.abs(np.array(old) - np.array(u["normal"])).max()))
                            diff["normalizer"].append(float(max(abs(q[1] - nrm[0]), abs(q[2] - q[0] - nrm[1]))))
        out[det] = {n: {"max_abs_diff": float(max(v)), "n_units": len(v)} for n, v in diff.items() if v}
    return out
