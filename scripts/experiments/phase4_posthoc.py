"""Phase 4, POST-HOC EXPLORATORY diagnostics, written on 2026-12-07 after the confirmatory results were known.
Nothing here changes a verdict of H2', H3' or H4'.

A. FAR calibration error. Mean over (K) of |mean realized FAR - alpha| for raw vs support-normalized transferred
   thresholds, from the descriptive block ``mean_realized_far`` of h3_results.json (no image is read).
B. "shift" corruption. Share of the top-1% patches (those that form the image score) that lie in the border band filled
   by reflection, on shifted val_normal images of MVTec AD and VisA (K = 8, seed 42). The same band positions on the
   unshifted images are the reference. Image scores are also recomputed without the band. No test image is read, and
   MPDD is left out because plan v5 (11.3) restricts its val_normal pool.
C. Latency matching of B*. Per-unit latency of the foveated system at B* vs the 672-px pass, and B* recomputed on
   subsets of the profiling units.
D. Budget sensitivity of H2'. The 16-test primary family is recomputed at every B in {2, 4, 8, 16} (own Holm family per B).

``--reuse-shift`` keeps the stored block B instead of recomputing it.

Output: outputs/results/phase4/posthoc_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import time

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from h2_h4_analysis import SHOTS, family, units

from fsiad.data.datasets import ValNormalSet
from fsiad.data.splits import load_split
from fsiad.evaluation.baseline_runner import load_rgb
from fsiad.evaluation.phase4_primary import PHASE4, corrupt
from fsiad.models.foveated import FoveatedPrimary
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.seeding import environment_fingerprint, seed_everything

SEED, K = 42, 8


def far_calibration(h3: dict) -> dict:
    out = {}
    for key, v in h3["mean_realized_far"].items():
        d, a, _k = key.split("|")
        r = out.setdefault(f"{d}|{a}", {"alpha": float(a[1:]), "far_raw": [], "far_norm": []})
        r["far_raw"].append(v["far_raw"])
        r["far_norm"].append(v["far_norm"])
    for r in out.values():
        for s in ("raw", "norm"):
            x = np.asarray(r[f"far_{s}"])
            r[f"mean_far_{s}"] = float(x.mean())
            r[f"mean_abs_error_{s}"] = float(np.abs(x - r["alpha"]).mean())
    return out


def band_mask(shape: tuple[int, int], grid: tuple[int, int]) -> np.ndarray:
    """Patches whose footprint, dilated by one patch, touches pixels that the shift filled by reflection."""
    h, w = shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)
    M[:, 2] += (0.03 * w, 0.03 * h)
    filled = cv2.warpAffine(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) == 0
    s = 448.0 / min(h, w)
    f = cv2.resize(filled.astype(np.float32), (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    f = f[:grid[0] * 14, :grid[1] * 14].reshape(grid[0], 14, grid[1], 14).max(axis=(1, 3)) > 0
    return cv2.dilate(f.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool).ravel()


def top_share_and_score(d: np.ndarray, band: np.ndarray) -> tuple[float, float, float]:
    n = max(1, int(0.01 * d.size))
    top = np.argsort(-d)[:n]
    inner = np.sort(d[~band])[::-1]
    return float(band[top].mean()), float(d[top].mean()), float(inner[:max(1, int(0.01 * inner.size))].mean())


def shift_band(log) -> dict:
    out = {}
    for ds in ("mvtec_ad", "visa"):
        fov = FoveatedPrimary(ds, with_672=False)
        for cat, sp in load_split(ds, K, SEED)["categories"].items():
            fov.fit([load_rgb(p) for p in sp["support"]], cat)
            rows = []
            for p in ValNormalSet(ds, cat, SEED).images:
                img = load_rgb(p)
                tok, grid, mask = fov.coarse_tokens(img, cat)
                band = band_mask(img.shape[:2], grid)
                clean = top_share_and_score(fov.coarse_scores(tok, mask), band)
                tok, grid, mask = fov.coarse_tokens(corrupt(img, None, "shift")[0], cat)
                rows.append((float(band.mean()), *clean, *top_share_and_score(fov.coarse_scores(tok, mask), band)))
            m = np.mean(rows, axis=0)
            out[f"{ds}|{cat}"] = {"n_images": len(rows), "band_area_fraction": m[0],
                                  "top1pct_share_in_band_clean": m[1], "top1pct_share_in_band_shift": m[4],
                                  "score_ratio_shift_over_clean": m[5] / m[2],
                                  "score_ratio_shift_over_clean_without_band": m[6] / m[3]}
            log.info(f"shift band {ds}/{cat}: " + ", ".join(f"{k} {v:.2f}" for k, v in out[f"{ds}|{cat}"].items()))
    return out


def latency_matching(profile: dict) -> dict:
    b = profile["summary"]["B_star"]
    lat = {k: {s: v["latency_ms"]["mean"] for s, v in u["systems"].items()} for k, u in profile["units"].items()}

    def bstar(units):
        mean = {s: float(np.mean([lat[u][s] for u in units])) for s in lat[units[0]]}
        ok = [x for x in (2, 4, 8, 16) if mean[f"foveated_B{x}"] <= mean["single_672"]]
        return {"B_star": max(ok) if ok else None, "mean_latency_ms": mean}

    allu = list(lat)
    return {"per_unit_ms": {u: {"foveated": lat[u][f"foveated_B{b}"], "single_672": lat[u]["single_672"],
                                "foveated_not_slower": lat[u][f"foveated_B{b}"] <= lat[u]["single_672"]} for u in allu},
            "B_star_unmasked_units": bstar([u for u in allu if "carpet" in u or "tubes" in u]),
            "B_star_masked_units": bstar([u for u in allu if "screw" in u or "pcb1" in u]),
            "B_star_without_mpdd": bstar([u for u in allu if "mpdd" not in u])}


def budget_sensitivity() -> dict:
    data = {(ds, k): units(ds, k) for ds in ("mvtec_ad", "visa") for k in SHOTS}
    out = {}
    for b in (2, 4, 8, 16):
        t = family(data, ("mvtec_ad", "visa"), "aupro", b)["tests"]
        out[f"B{b}"] = {"n_tests": len(t), "n_foveated_better_holm": sum(v["foveation_better"] for v in t.values()),
                        "n_672_better_holm": sum(v["reject_h0"] and not v["foveation_better"] for v in t.values()),
                        "supported": all(v["foveation_better"] for v in t.values()), "tests": t}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reuse-shift", action="store_true")
    args = ap.parse_args()
    log = get_logger("phase4_posthoc")
    out = PHASE4 / "posthoc_diagnostics.json"
    shift = json.loads(out.read_text("utf-8"))["shift_band"] if args.reuse_shift else None
    seed_everything(SEED)
    h3 = json.loads((PHASE4 / "h3_results.json").read_text("utf-8"))
    profile = json.loads((PHASE4 / "profile_phase4.json").read_text("utf-8"))
    res = {"status": "POST-HOC EXPLORATORY; not pre-registered; changes no hypothesis verdict",
           "far_calibration": far_calibration(h3), "latency_matching": latency_matching(profile),
           "h2_budget_sensitivity": budget_sensitivity(),
           "shift_band": shift or shift_band(log), "shift_band_settings": {"K": K, "seed": SEED, "data": "support and val_normal only"},
           "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(out, res)


if __name__ == "__main__":
    main()
