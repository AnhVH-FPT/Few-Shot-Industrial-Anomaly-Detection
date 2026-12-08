"""Task 5.8: H6 on MVTec AD 2 (plan v6, Section 12).

    python scripts/experiments/run_h6.py --stage gate       # reproduce stored Phase 4 scores with the H6 code path
    python scripts/experiments/run_h6.py --stage score --auto-resume
    python scripts/experiments/run_h6.py --stage analyze    # verdict; refuses to overwrite an existing one

Outputs: outputs/results/h6/{reproduction_gate.json, units/, h6_results.json}
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.evaluation.h6_runner import H6, IMAGE_SETS, SET_NAMES, THRESHOLDS, reproduction_gate, run, unit_path, verify_inputs
from fsiad.metrics.calibration import far_spread, realized_far
from fsiad.metrics.h6 import ALPHAS, SCORES, h6_verdict, level_error, normalize_image
from fsiad.metrics.stats import test_family
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LOGS, PROJECT_ROOT
from fsiad.utils.seeding import environment_fingerprint

SHOTS, SEEDS = (1, 2, 4, 8), (42, 123, 456, 789, 2026)
SOURCES = ("mvtec_ad", "visa")
GATE_UNITS = [("mvtec_ad", "screw", 1, 42), ("mvtec_ad", "carpet", 8, 123), ("visa", "pcb1", 2, 456), ("mpdd", "tubes", 1, 789),
              ("mpdd", "tubes", 8, 2026)]          # masked and unmasked categories, K = 1 and K >= 2


def rates(units: dict, thr: dict, cats: list[str], image_set: str) -> dict:
    """rate[source][alpha][raw|norm]: share of images above the threshold, array (pairs, categories)."""
    out = {}
    for src in SOURCES:
        out[src] = {}
        for a in ALPHAS:
            rows = {s: [] for s in SCORES}
            for k in SHOTS:
                for seed in SEEDS:
                    t = thr[f"{src}|a{a}|k{k}|s{seed}"]
                    u = [units[(k, seed, c)] for c in cats]
                    rows["raw"].append([realized_far(x["image_scores_raw"][image_set], t["raw"]) for x in u])
                    rows["norm"].append([realized_far(normalize_image(x["image_scores_raw"][image_set], x["image_normalizer"]), t["norm"])
                                         for x in u])
            out[src][a] = {s: np.array(v) for s, v in rows.items()}
    return out


def auroc(normal, anomalous) -> float:
    n, a = np.asarray(normal)[None, :], np.asarray(anomalous)[:, None]
    return float(np.mean((a > n) + 0.5 * (a == n)))


def analyze(log) -> None:
    out = H6 / "h6_results.json"
    if out.exists():
        raise SystemExit("h6_results.json exists; the verdict is final (plan v6, Section 12.5)")
    frozen = verify_inputs()
    sets = read_json(PROJECT_ROOT / IMAGE_SETS)["categories"]
    thr = read_json(PROJECT_ROOT / THRESHOLDS)["thresholds"]
    cats = sorted(sets)
    units = {(k, s, c): read_json(unit_path(k, s, c)) for k in SHOTS for s in SEEDS for c in cats}
    if any(u is None for u in units.values()):
        raise SystemExit("H6 units are incomplete; run --stage score --auto-resume")
    far = rates(units, thr, cats, "primary_normal")
    verdict = h6_verdict(far)
    pairs = [(k, s) for k in SHOTS for s in SEEDS]

    def summary(r: dict) -> dict:
        res = {}
        for src in SOURCES:
            for a in ALPHAS:
                for s in SCORES:
                    x = r[src][a][s]
                    ok = np.isfinite(x).all(axis=0)                      # categories that have images in this set
                    res[f"{src}|a{a}|{s}"] = {
                        "mean": float(x[:, ok].mean()), "per_category": {c: float(x[:, i].mean()) for i, c in enumerate(cats) if ok[i]},
                        "per_k": {str(k): float(x[[i for i, p in enumerate(pairs) if p[0] == k]][:, ok].mean()) for k in SHOTS}}
        return res

    per_source = {src: test_family({f"a{a}": (level_error(far[src][a]["raw"], a), level_error(far[src][a]["norm"], a)) for a in ALPHAS})
                  for src in SOURCES}
    spread = {f"{src}|a{a}|{s}": float(np.mean([far_spread(dict(zip(cats, row)))["std"] for row in far[src][a][s]]))
              for src in SOURCES for a in ALPHAS for s in SCORES}
    roc = {str(k): [float(np.mean([auroc(units[(k, s, c)]["image_scores_raw"]["primary_normal"],
                                         units[(k, s, c)]["image_scores_raw"]["primary_anomalous"]) for c in cats])) for s in SEEDS]
           for k in SHOTS}
    atomic_write_json(out, {
        "hypothesis": "H6 (plan v6, Section 12.4)", **verdict,
        "secondary_descriptive": {
            "per_source_level_error_tests": per_source, "far_primary_normal": summary(far),
            "far_spread_across_categories": spread,
            "far_lighting_shift_normal": summary(rates(units, thr, cats, "lighting_shift_normal")),
            "detection_rate_primary_anomalous": summary(rates(units, thr, cats, "primary_anomalous")),
            "image_auroc_by_k": {k: {"mean": float(np.mean(v)), "std_over_seeds": float(np.std(v, ddof=1))} for k, v in roc.items()}},
        "n_images": {c: {n: len(sets[c][n]) for n in SET_NAMES} for c in cats}, "frozen_inputs": frozen,
        "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info(f"H6: criterion A {verdict['criterion_A']}, criterion B {verdict['criterion_B']}, supported {verdict['supported']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("gate", "score", "analyze"), required=True)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("h6", run_log=LOGS / "runs" / "h6.log")
    if args.stage == "gate":
        res = reproduction_gate(GATE_UNITS, log)
        atomic_write_json(H6 / "reproduction_gate.json", {**res, "environment": environment_fingerprint()})
        log.info(f"H6 reproduction gate: {'PASSED' if res['passed'] else 'FAILED'}")
    elif args.stage == "score":
        run(SHOTS, SEEDS, args.auto_resume, log)
    else:
        analyze(log)


if __name__ == "__main__":
    main()
