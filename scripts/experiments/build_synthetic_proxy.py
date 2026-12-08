"""Phase 2 / Step 2.3: build the frozen synthetic development proxy on val_normal images.

For every (dataset, category, seed) a recipe with 16 normals, 16 geometric and 16 non-geometric synthetic
anomalies is written to outputs/synthetic/. Images are regenerated on demand (fsiad.synthetic.materialize) and
verified against stored SHA-256 digests. A determinism re-check and a preview figure are produced.

Usage (from repository root):
    python scripts/experiments/build_synthetic_proxy.py --auto-resume
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
import numpy as np

from fsiad.data.splits import load_split
from fsiad.reporting.checklist import record_task
from fsiad.reporting.figures import apply_style, save_figure
from fsiad.synthetic.generator import GENERATOR_VERSION, TYPES
from fsiad.synthetic.proxy import build_recipe, load_recipe, materialize
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.checkpoint import ResumableState
from fsiad.utils.config import load_config
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import CHECKPOINTS, CONFIG_EXPERIMENTS, RESULTS, phase_figures
from fsiad.utils.seeding import environment_fingerprint

DATASETS = ("mvtec_ad", "visa")


def preview(units, out_stem) -> dict:
    import matplotlib.pyplot as plt

    apply_style()
    picks = [("mvtec_ad", "screw"), ("mvtec_ad", "transistor"), ("visa", "pcb1"), ("visa", "candle")]
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.2, 7.4))
    for r, (ds, cat) in enumerate(picks):
        rec = load_recipe(ds, cat, 42)
        by_type = {}
        for it in rec["anomalies"]:
            by_type.setdefault(it["type"], it)
        for c, kind in enumerate(TYPES):
            img, mask = materialize(by_type[kind])
            ax = axes[r, c]
            ax.imshow(img)
            ax.contour(mask, levels=[0.5], colors="red", linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(kind, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{ds}\n{cat}", fontsize=7)
    fig.tight_layout()
    return save_figure(fig, out_stem)


def area_figure(stats, out_stem) -> dict:
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bins = np.logspace(-5, 0, 41)
    for kind in TYPES:
        ax.hist(np.clip(stats[kind], 1e-5, 1), bins=bins, histtype="step", label=kind)
    ax.set_xscale("log")
    for x in (1e-3, 1e-2):
        ax.axvline(x, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("ground-truth area (fraction of image)")
    ax.set_ylabel("count")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    return save_figure(fig, out_stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(CONFIG_EXPERIMENTS / "phase2_protocol.yaml"))
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger("synthetic_proxy")
    state = ResumableState(CHECKPOINTS / f"synthetic_proxy_v{GENERATOR_VERSION}.state.json", resume=args.auto_resume,
                           meta={"generator_version": GENERATOR_VERSION})
    units = [(ds, cat, s) for ds in DATASETS for s in cfg["seeds"] for cat in load_split(ds, 1, s)["categories"]]
    t0 = time.time()
    for n, (ds, cat, s) in enumerate(units):
        key = f"{ds}|{cat}|{s}"
        if state.is_done(key):
            continue
        rec = build_recipe(ds, cat, s)
        state.mark_done(key, info={"n_anomalies": len(rec["anomalies"])})
        if (n + 1) % 20 == 0:
            log.info(f"proxy recipes: {n + 1}/{len(units)} ({time.time() - t0:.0f} s)")

    # summary statistics and determinism re-check (regenerate one item per recipe and compare digests)
    areas, accepted, reliable, n_ds = defaultdict(list), Counter(), Counter(), Counter()
    total = Counter()
    rng = np.random.default_rng(2026)
    rechecked = 0
    for ds, cat, s in units:
        rec = load_recipe(ds, cat, s)
        for it in rec["anomalies"]:
            areas[it["type"]].append(it["params"]["mask_area_frac"])
            total[it["type"]] += 1
            accepted[it["type"]] += int(it["params"]["accepted"])
            reliable[ds] += int(it["params"]["foreground_reliable"])
            n_ds[ds] += 1
        it = rec["anomalies"][int(rng.integers(len(rec["anomalies"])))]
        materialize(it, verify=True)
        rechecked += 1
    figs = {"preview": preview(units, phase_figures(2) / "synthetic_proxy_examples"),
            "areas": area_figure(areas, phase_figures(2) / "synthetic_proxy_area_distribution")}
    summary = {"generator_version": GENERATOR_VERSION, "n_recipes": len(units),
               "n_anomalies": int(sum(total.values())), "per_type": {
                   k: {"n": total[k], "accepted_fraction": accepted[k] / max(1, total[k]),
                       "area_frac_median": float(np.median(areas[k])), "area_frac_p05": float(np.percentile(areas[k], 5)),
                       "area_frac_p95": float(np.percentile(areas[k], 95))} for k in TYPES},
               "foreground_reliable_fraction": {ds: reliable[ds] / max(1, n_ds[ds]) for ds in DATASETS},
               "determinism_recheck": {"items": rechecked, "passed": True}, "figures": figs,
               "environment": environment_fingerprint(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(RESULTS / "synthetic_proxy_summary.json", summary)
    log.info(f"synthetic proxy complete: {summary['n_anomalies']} anomalies in {len(units)} recipes; "
             f"determinism re-check passed on {rechecked} items")
    record_task("2.3", "[DONE]",
                evidence=(f"Frozen generator v{GENERATOR_VERSION} (displacement, rotation, CutPaste, blob 0.01-2%): "
                          f"{len(units)} recipes, {summary['n_anomalies']} anomalies (16 geometric + 16 non-geometric "
                          f"per category and seed) on val_normal only; digests re-verified on {rechecked} items."),
                files=["src/fsiad/synthetic/", f"outputs/synthetic/v{GENERATOR_VERSION}/", "outputs/results/synthetic_proxy_summary.json",
                       "outputs/figures/phase2/synthetic_proxy_examples.pdf"], log=log)


if __name__ == "__main__":
    main()
