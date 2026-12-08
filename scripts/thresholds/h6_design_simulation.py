"""Planning simulation for the proposed hypothesis H6 (draft amendment v6). It decides nothing and tests nothing.

H6 asks whether a support-normalized threshold transferred from MVTec AD or VisA gives a mean false-alarm rate (FAR) closer
to its target than the raw threshold on a dataset that has not been used. Here the same rule is applied to the existing
per-unit score files (outputs/results/phase4/p4_scores/), which contain test results that are already known.

* ``observed``: the draft criteria evaluated on MPDD, the only existing target that is not a source.
* ``simulated``: for each source, 8 categories are drawn without replacement from the categories of the other datasets, and
  n_normal of their normal test images are drawn per category. Share of draws that meet the criteria, per source.
* ``simulated_joint``: the draft criteria A and B on two sources together. Except for MPDD, no category is a target of both
  sources, so the two sources use independent category draws. This is an approximation.

Criteria compared
  1  per source and alpha: smaller |mean FAR - alpha| than the raw threshold, Holm p < 0.05 (first idea, proposal P4-2)
  A  per alpha: smaller worst-case error, max over the two sources of |mean FAR - alpha|, Holm p < 0.05 (3 tests)
  B  per source and alpha: mean normalized FAR within a factor of the target

The draws come from the datasets that suggested the hypothesis, so the shares are optimistic and are not a power guarantee.

Output: outputs/results/h6_design_simulation.json
"""
from __future__ import annotations

import time

import _bootstrap  # noqa: F401
import numpy as np

from h3_analysis import ALPHA_IMG, SEEDS, SHOTS, load, norm_img

from fsiad.metrics.calibration import split_conformal_threshold
from fsiad.metrics.stats import test_family
from fsiad.utils.atomic_io import atomic_write_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import RESULTS
from fsiad.utils.seeding import environment_fingerprint

SOURCES = ("mvtec_ad", "visa")
DATASETS = ("mvtec_ad", "visa", "mpdd")
N_CATEGORIES, N_NORMAL, N_DRAWS = 8, 45, 500
RATIO = (0.5, 2.0)


def thresholds(data: dict, src: str) -> dict:
    out = {}
    for k in SHOTS:
        for s in SEEDS:
            units = data[(src, k, s)].values()
            raw = np.concatenate([u["val_normal_image_scores_raw"] for u in units])
            nrm = np.concatenate([norm_img(u, u["val_normal_image_scores_raw"]) for u in units])
            for a in ALPHA_IMG:
                out[(k, s, a)] = (split_conformal_threshold(raw, a)[0], split_conformal_threshold(nrm, a)[0])
    return out


def mean_far(data: dict, thr: dict, cats: list[tuple[str, str]], rng=None) -> dict:
    """{alpha: (raw, norm)} with one category-averaged FAR per (K, seed). ``rng`` subsamples the normal images."""
    far = {a: ([], []) for a in ALPHA_IMG}
    pick = {}
    for k in SHOTS:
        for s in SEEDS:
            scores = []
            for ds, c in cats:
                u = data[(ds, k, s)][c]
                x = np.asarray(u["test_image_scores_raw"])[np.asarray(u["test_labels"]) == 0]
                if rng is not None:                       # the same images for every (K, seed), as in a real test set
                    if (ds, c) not in pick:
                        pick[(ds, c)] = rng.permutation(len(x))[:N_NORMAL]
                    x = x[pick[(ds, c)]]
                scores.append((x, norm_img(u, x)))
            for a in ALPHA_IMG:
                tr, tn = thr[(k, s, a)]
                far[a][0].append(np.mean([np.mean(r > tr) for r, _ in scores]))
                far[a][1].append(np.mean([np.mean(n > tn) for _, n in scores]))
    return {a: (np.array(r), np.array(n)) for a, (r, n) in far.items()}


def judge(far_by_source: dict) -> dict:
    """Criterion 1: smaller |mean FAR - alpha| with Holm p < 0.05 in every test. Criterion 2: mean normalized FAR within
    [0.5, 2] x alpha for every source and alpha."""
    comps = {f"{src}|a{a}": (np.abs(r - a), np.abs(n - a)) for src, f in far_by_source.items() for a, (r, n) in f.items()}
    tests = test_family(comps)["tests"]
    rows = {}
    for src, f in far_by_source.items():
        for a, (r, n) in f.items():
            t, (er, en) = tests[f"{src}|a{a}"], comps[f"{src}|a{a}"]
            rows[f"{src}|a{a}"] = {"mean_far_raw": float(r.mean()), "mean_far_norm": float(n.mean()),
                                   "mean_error_raw": float(er.mean()), "mean_error_norm": float(en.mean()),
                                   "p_holm": float(t["p_holm"]),
                                   "closer": bool(t["reject_h0"] and np.median(er - en) > 0),
                                   "within_factor_2": bool(RATIO[0] * a <= n.mean() <= RATIO[1] * a)}
    return {"tests": rows, "criterion_1": all(v["closer"] for v in rows.values()),
            "criterion_2": all(v["within_factor_2"] for v in rows.values())}


def within(far: dict, which: int, factor: float) -> bool:
    return all(a / factor <= f[a][which].mean() <= a * factor for f in far.values() for a in ALPHA_IMG)


def worst_case(far: dict) -> bool:
    err = {f"a{a}": tuple(np.max([np.abs(f[a][w] - a) for f in far.values()], axis=0) for w in (0, 1)) for a in ALPHA_IMG}
    tests = test_family(err)["tests"]
    return all(tests[n]["reject_h0"] and np.median(r - m) > 0 for n, (r, m) in err.items())


def main() -> None:
    log = get_logger("h6_design_simulation")
    data = {(ds, k, s): load(ds, k, s) for ds in DATASETS for k in SHOTS for s in SEEDS}
    cats = {ds: [(ds, c) for c in data[(ds, 1, 42)]] for ds in DATASETS}
    thr = {src: thresholds(data, src) for src in SOURCES}
    observed = judge({src: mean_far(data, thr[src], cats["mpdd"]) for src in SOURCES})
    rng = np.random.default_rng(2026)
    sim, fars = {}, {}
    for src in SOURCES:
        pool = [c for ds in DATASETS if ds != src for c in cats[ds]]
        res, fars[src] = [], []
        for _ in range(N_DRAWS):
            draw = [pool[i] for i in rng.choice(len(pool), N_CATEGORIES, replace=False)]
            fars[src].append(mean_far(data, thr[src], draw, rng))
            res.append(judge({src: fars[src][-1]}))
        sim[src] = {"n_categories_in_pool": len(pool),
                    "share_criterion_1": float(np.mean([r["criterion_1"] for r in res])),
                    "share_criterion_2": float(np.mean([r["criterion_2"] for r in res])),
                    "share_both": float(np.mean([r["criterion_1"] and r["criterion_2"] for r in res])),
                    "share_closer_per_alpha": {str(a): float(np.mean([r["tests"][f"{src}|a{a}"]["closer"] for r in res]))
                                               for a in ALPHA_IMG},
                    "share_within_factor_2_per_alpha": {
                        str(a): float(np.mean([r["tests"][f"{src}|a{a}"]["within_factor_2"] for r in res])) for a in ALPHA_IMG}}
        log.info(f"H6 planning, source {src}: {sim[src]}")
    both = [dict(zip(SOURCES, f)) for f in zip(*(fars[src] for src in SOURCES))]
    A = np.array([worst_case(f) for f in both])
    joint = {"share_A": float(A.mean())}
    for factor in (1.5, 2.0):
        B = np.array([within(f, 1, factor) for f in both])
        joint[f"factor_{factor}"] = {"share_B_normalized": float(B.mean()), "share_A_and_B": float((A & B).mean()),
                                     "share_B_raw": float(np.mean([within(f, 0, factor) for f in both]))}
    joint["share_criterion_1_both_sources"] = float(np.mean([judge(f)["criterion_1"] for f in both]))
    mp = {src: mean_far(data, thr[src], cats["mpdd"]) for src in SOURCES}
    joint["observed_mpdd"] = {"A": worst_case(mp), **{f"B_factor_{x}": within(mp, 1, x) for x in (1.5, 2.0)}}
    log.info(f"H6 planning, joint: {joint}")
    atomic_write_json(RESULTS / "h6_design_simulation.json", {
        "status": "PLANNING ONLY; uses known test results of the datasets that suggested H6; optimistic",
        "settings": {"n_categories": N_CATEGORIES, "n_normal_per_category": N_NORMAL, "n_draws": N_DRAWS, "ratio": RATIO,
                     "holm_family_in_simulation": "3 tests (one source); the draft family has 6"},
        "observed_mpdd": observed, "simulated": sim, "simulated_joint": joint, "environment": environment_fingerprint(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info(f"H6 planning, MPDD observed: criterion 1 {observed['criterion_1']}, criterion 2 {observed['criterion_2']}")


if __name__ == "__main__":
    main()
