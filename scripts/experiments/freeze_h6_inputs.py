"""Fix every input of H6 before MVTec AD 2 is scored (plan v6, Sections 12.2 and 12.3).

1. Compute the transferred thresholds from the stored Phase 4 files of the sources MVTec AD and VisA (val_normal scores only).
   They must equal the thresholds stored by the H3' analysis.
2. Hash the thresholds, the manifest, the image sets and the split index into logs/system/frozen_plans.json ("h6_inputs").

The script refuses to run again once the inputs are frozen.
"""
from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401

from h3_analysis import SEEDS, SHOTS, load

from fsiad.data.splits import file_sha256
from fsiad.evaluation.h6_runner import H6, IMAGE_SETS, THRESHOLDS
from fsiad.metrics.h6 import ALPHAS, source_thresholds
from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import FROZEN_PLANS, PROJECT_ROOT, RESULTS

SOURCES = ("mvtec_ad", "visa")
FILES = (THRESHOLDS, "data/processed/manifests/mvtec_ad_2.csv", IMAGE_SETS, "data/splits/mvtec_ad_2/index.json")


def main() -> None:
    log = get_logger("freeze_h6_inputs")
    state = read_json(FROZEN_PLANS)
    if "h6_inputs" in state:
        raise SystemExit("H6 inputs are already frozen")
    if (H6 / "units").exists():
        raise SystemExit("H6 scores exist already; the inputs can no longer be frozen in advance")
    if state["plans"]["03_research_plan_and_preregistration"]["versions"][-1]["version"] < 6:
        raise SystemExit("plan v6 is not frozen")
    h3 = json.loads((RESULTS / "phase4" / "h3_results.json").read_text("utf-8"))["cells"]
    thr = {}
    for src in SOURCES:
        tgt = "visa" if src == "mvtec_ad" else "mvtec_ad"
        for k in SHOTS:
            for s in SEEDS:
                units = {c: (u["val_normal_image_scores_raw"], u["normalizers"]["image"]) for c, u in load(src, k, s).items()}
                for a in ALPHAS:
                    t = source_thresholds(units, a)
                    ref = h3[f"{src}->{tgt}|a{a}|k{k}|s{s}"]
                    if t["raw"] != ref["thr_raw"] or t["norm"] != ref["thr_norm"]:
                        raise SystemExit(f"threshold differs from H3': {src} K={k} seed={s} alpha={a}")
                    thr[f"{src}|a{a}|k{k}|s{s}"] = t
    atomic_write_json(PROJECT_ROOT / THRESHOLDS, {"rule": "plan v6, Section 12.3; identical to H3'", "thresholds": thr})
    state["h6_inputs"] = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "files": {f: file_sha256(PROJECT_ROOT / f) for f in FILES},
                          "note": "hashed before any MVTec AD 2 image was scored (plan v6, Section 12)"}
    atomic_write_json(FROZEN_PLANS, state)
    log.info(f"H6 inputs frozen: {len(thr)} threshold pairs; files {state['h6_inputs']['files']}")


if __name__ == "__main__":
    main()
