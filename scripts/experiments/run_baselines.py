"""Phase 2 / Step 2.4: run the baselines on the shared fixed splits (2 datasets x 4 K x 5 seeds).

Usage (from repository root):
    python scripts/experiments/run_baselines.py --methods anomalydino_vits14_agnostic patchcore_wrn50 --auto-resume
    python scripts/experiments/run_baselines.py --methods all --auto-resume
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from fsiad.evaluation.baseline_runner import run_method
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CONFIG_EXPERIMENTS

METHODS = ("anomalydino_vits14_agnostic", "anomalydino_vits14_no_aug", "anomalydino_vitb14_agnostic",
           "anomalydino_vitb14_no_aug", "subspacead_vitb14", "patchcore_wrn50", "winclip_plus", "duoad_vitb14")
# Sensitivity rows (accepted proposals P2-5 / P2-6, PI instruction 2026-12-04): not part of the core comparison set.
# Plan v4, Section 10.1 (accepted proposal P3-pre-1): secondary H1 comparator, run separately.
EXTRA_METHODS = ("dplmad_vitb14",)
SENSITIVITY_METHODS = ("patchcore_wrn50_native", "subspacead_vitl14", "anomalydino_vitl14_agnostic")


def build(name: str, half: bool):
    if name.startswith("anomalydino_"):
        from fsiad.baselines.anomalydino import AnomalyDINO
        _, variant, *mode = name.split("_")
        return AnomalyDINO(variant, "_".join(mode), half=half)
    if name.startswith("subspacead_"):
        from fsiad.baselines.subspacead import SubspaceAD
        return SubspaceAD(name.split("_")[1], half=half)
    if name == "patchcore_wrn50_native":
        from fsiad.baselines.patchcore import PatchCoreNative
        return PatchCoreNative()
    if name == "patchcore_wrn50":
        from fsiad.baselines.patchcore import PatchCore
        return PatchCore()
    if name == "winclip_plus":
        from fsiad.baselines.winclip import WinCLIPPlus
        return WinCLIPPlus(half=half)
    if name.startswith("dplmad_"):
        from fsiad.baselines.dplm_ad import DPLMAD
        return DPLMAD(name.split("_")[1], half=half)
    if name == "duoad_vitb14":
        from fsiad.baselines.duoad import DuoAD
        return DuoAD("vitb14", half=half)
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(CONFIG_EXPERIMENTS / "phase2_protocol.yaml"))
    ap.add_argument("--methods", nargs="+", default=["all"])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--shots", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("baselines")
    names = METHODS if args.methods == ["all"] else (SENSITIVITY_METHODS if args.methods == ["sensitivity"] else args.methods)
    for name in names:
        method = build(name, cfg["fp16"])
        log.info(f"running {name}: {method.config()}")
        run_method(method, args.datasets or cfg["datasets"], args.shots or cfg["shots"], args.seeds or cfg["seeds"],
                   args.auto_resume, log, args.categories)
        del method


if __name__ == "__main__":
    main()
