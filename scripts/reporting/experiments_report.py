"""Phase 5, tasks 5.8 to 5.13: report on H6, the three Phase 4 follow-up analyses, the threshold study and the K-shot limit, with paper-ready figures and tables.

    python scripts/reporting/experiments_report.py

All figures and tables come from outputs/results/. The interpretation is in src/P5_experiment_findings.md and is embedded.
Output: research/reports/phase5_paper_writing/P5_experiments_report.docx. This is not the Phase 5 review (task 5.6).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reporting"))
import _bootstrap  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fsiad.reporting.docx_builder import render_markdown  # noqa: E402
from fsiad.reporting.figures import CAT, INK_MUTED, apply_style, md_table, save_figure, write_table  # noqa: E402
from fsiad.utils.atomic_io import atomic_write_text, read_json  # noqa: E402
from fsiad.utils.logging_utils import get_logger  # noqa: E402
from fsiad.utils.paths import RESULTS, phase_dir, phase_figures, phase_src, phase_tables, rel  # noqa: E402

DS = {"mvtec_ad": "MVTec AD", "visa": "VisA", "mpdd": "MPDD"}
ALPHAS, SHOTS = (0.05, 0.1, 0.2), ("1", "2", "4", "8")
FU = RESULTS / "phase4_followup"
p1 = lambda x: f"{100 * x:.1f}"  # noqa: E731
SYS = {"primary_vitb14_448": "Primary (ViT-B, 448 px)", "anomalydino_vits14_agnostic": "ViT-S, 448 px", "foveated_B8": "Foveated, B = 8",
       "single_672": "ViT-B, 672 px"}
DET = {"anomalydino_vitb14_agnostic": "AnomalyDINO", "patchcore_wrn50": "PatchCore", "winclip_plus": "WinCLIP+", "subspacead_vitb14": "SubspaceAD"}
RULE = {"support_max": "Support maximum", "support_gauss": "Support, normal quantile", "support_t": "Support, t prediction limit", "raw": "Transfer, raw score",
        "center": "Transfer, centered", "ratio": "Transfer, ratio to median", "mean_sd": "Transfer, mean/SD", "median_mad": "Transfer, median/MAD",
        "median_iqr": "Transfer, median/IQR"}


def main() -> None:
    log = get_logger("experiments_report")
    figs, tabs, md, files = phase_figures(5), phase_tables(5), [], []
    apply_style()
    n = {"t": 0}

    def table(rows, cols, stem, caption):
        n["t"] += 1
        files.extend(rel(p) for p in write_table(rows, cols, tabs / stem, caption, f"tab:{stem}", align="l" + "r" * (len(cols) - 1)).values())
        md.append(f"**Table {n['t']}.** {caption}\n\n{md_table(rows, cols)}\n")

    def figure(fig, stem, caption):
        out = save_figure(fig, figs / stem)
        files.extend(rel(p) for p in out.values())
        md.append(f"![{caption}]({rel(out['png'])})\n")

    # ------------------------------------------------------------------ H6
    h6 = read_json(RESULTS / "h6" / "h6_results.json")
    sec, B = h6["secondary_descriptive"], h6["criterion_B_levels"]
    md.append("# 1. H6: calibration of transferred thresholds on MVTec AD 2\n")
    md.append(f"**Verdict from `h6_results.json`:** criterion A {'met' if h6['criterion_A'] else 'not met'}, criterion B "
              f"{'met' if h6['criterion_B'] else 'not met'}; H6 is **{'supported' if h6['supported'] else 'not supported'}**.\n")
    table([[f"{100 * a:.0f}%", t["n"], p1(t["mean_worst_error_raw"]), p1(t["mean_worst_error_norm"]), p1(t["median_diff"]),
            f"[{p1(t['ci95_median_diff'][0])}, {p1(t['ci95_median_diff'][1])}]", f"{t['rank_biserial']:.2f}", f"{t['p_holm']:.1e}"]
           for a in ALPHAS for t in [h6["criterion_A_worst_case_family"]["tests"][f"a{a}"]]],
          ["Target", "Pairs", "Raw error", "Normalized error", "Median reduction", "95% CI", "r", "Holm p"], "tab_h6_criterion_a",
          "H6, criterion A: worst-case level error over the two sources (percentage points), 20 (K, seed) pairs.")
    table([[DS[s], f"{100 * a:.0f}%", *[x for c in ("raw", "norm") for v in [B[f"{s}|a{a}"][c]]
                                        for x in (p1(v["mean_far"]), f"[{p1(v['ci95_over_categories'][0])}, {p1(v['ci95_over_categories'][1])}]",
                                                  "yes" if v["within_factor_2"] else "no")]] for s in ("mvtec_ad", "visa") for a in ALPHAS],
          ["Source", "Target", "Raw FAR", "95% CI", "In range", "Normalized FAR", "95% CI", "In range"], "tab_h6_criterion_b",
          "H6, criterion B: mean FAR (%) on MVTec AD 2 with a bootstrap interval over the eight categories. The range is half to twice the target; "
          "only the normalized columns enter the verdict.")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, s in zip(axes, ("mvtec_ad", "visa")):
        x = np.array([100 * a for a in ALPHAS])
        ax.fill_between([0, 22], [0, 11], [0, 44], color=INK_MUTED, alpha=0.12, lw=0, label="Half to twice the target")
        ax.plot([0, 22], [0, 22], color=INK_MUTED, lw=0.8, ls="--", label="Target")
        for j, (c, lab) in enumerate((("raw", "Raw score"), ("norm", "Normalized score"))):
            v = [B[f"{s}|a{a}"][c] for a in ALPHAS]
            y = np.array([100 * z["mean_far"] for z in v])
            ci = 100 * np.array([z["ci95_over_categories"] for z in v]).T
            ax.errorbar(x + (j - 0.5) * 0.5, y, yerr=np.abs(ci - y), color=CAT[1 - j], marker="os"[j], ms=4, lw=1.4, capsize=2, label=lab)
        ax.set(title=f"Threshold from {DS[s]}", xlabel="Target FAR (%)", xticks=x, xlim=(2, 22), ylim=(0, 100))
    axes[0].set_ylabel("Realized FAR (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    figure(fig, "h6_calibration", "H6: realized against target FAR on MVTec AD 2. Mean over 20 (K, seed) pairs and eight categories; bars are 95% "
           "bootstrap intervals over categories.")
    far, shift, det = sec["far_primary_normal"], sec["far_lighting_shift_normal"], sec["detection_rate_primary_anomalous"]
    table([[DS[s], f"{100 * a:.0f}%", *[p1(far[f"{s}|a{a}|norm"]["per_k"][k]) for k in SHOTS], p1(shift[f"{s}|a{a}|norm"]["mean"]),
            p1(det[f"{s}|a{a}|norm"]["mean"]), p1(det[f"{s}|a{a}|raw"]["mean"])] for s in ("mvtec_ad", "visa") for a in ALPHAS],
          ["Source", "Target", "FAR K=1", "FAR K=2", "FAR K=4", "FAR K=8", "FAR other lighting", "Detection, norm.", "Detection, raw"],
          "tab_h6_secondary", "H6, descriptive: normalized FAR per K and under other lighting, and share of anomalous images above the threshold (%). "
          "Raw thresholds detect more because they also raise far more false alarms.")
    cats = list(h6["n_images"])
    table([[c, h6["n_images"][c]["primary_normal"], *[p1(far[f"{s}|a0.1|{v}"]["per_category"][c]) for s in ("mvtec_ad", "visa") for v in ("raw", "norm")]]
           for c in cats], ["Category", "Normal images", "MVTec AD raw", "MVTec AD norm.", "VisA raw", "VisA norm."], "tab_h6_per_category",
          "H6, descriptive: mean FAR (%) per category at the 10% target.")
    table([[f"K = {k}", f"{p1(sec['image_auroc_by_k'][k]['mean'])} ± {p1(sec['image_auroc_by_k'][k]['std_over_seeds'])}"] for k in SHOTS],
          ["Shots", "I-AUROC (%)"], "tab_h6_auroc", "MVTec AD 2, regular lighting: I-AUROC of the primary system, mean ± standard deviation over five seeds.")

    # ------------------------------------------------------------------ P4-3
    sc = read_json(FU / "shift_crop" / "summary.json")
    md.append("# 2. Camera shift without artificial borders (P4-3)\n")
    table([[DS[d], k[1:], *[f"{r[m][c]['mean']:.1f}" for m in ("image_auroc",) for c in ("clean", "shifted")], f"{r['image_auroc']['change']:+.1f}",
            f"{r['image_auroc']['change_phase4_reflected_border']:+.1f}", f"{r['aupro']['change']:+.1f}", r["n_anomalous_dropped"], r["n_anomalous_kept"]]
           for d, ks in sc["results"].items() for k, r in ks.items()],
          ["Dataset", "K", "Clean", "Shifted", "Change", "Change with reflected border", "AUPRO change", "Anom. dropped", "Anom. kept"],
          "tab_shift_crop", "Camera shift (3 degrees, 3% of width and height) on a common central window: I-AUROC (%) and changes in points, mean over "
          "five seeds. The reflected-border column is the invalid Phase 4 result on full images.")

    # ------------------------------------------------------------------ P4-4 / P4-5
    ag, pr = read_json(FU / "gpu_masking" / "agreement.json")["summary"], read_json(FU / "gpu_masking" / "profile.json")
    md.append("# 3. Background masking on the GPU and repeated latency profiles (P4-4, P4-5)\n")
    md.append(f"**Agreement.** {ag['n_identical_masks']} of {ag['n_images']} masks are identical. The largest share of differing patches in an image is "
              f"{100 * ag['max_share_of_differing_patches']:.2f}%, and the largest change of an image score is {ag['max_abs_image_score_diff']:.1e}. "
              f"All passes ran with exclusive use of the GPU by compute jobs: {'yes' if pr['all_passes_exclusive'] else 'no'}.\n")
    units = list(next(iter(pr["summary"].values()))["units"])
    name = lambda u: f"{u.split('|')[1]}, K={u.split('|')[2][1:]}"  # noqa: E731
    table([[SYS[b], w.upper(), *[f"{v['latency_ms_mean']:.0f} ± {v['latency_ms_std_between_runs']:.0f}" for u in units for v in [s["units"][u]]],
            f"{s['peak_vram_gb_k8']:.2f}", f"{s['n_unit_runs_within_250_ms']}/{s['n_unit_runs']}"]
           for b in SYS for w in ("cpu", "gpu") for s in [pr["summary"][f"{b}|{w}"]]],
          ["System", "Masking", *map(name, units), "VRAM K=8 (GB)", "Runs ≤ 250 ms"], "tab_gpu_masking_latency",
          "Latency per image (ms), mean ± standard deviation between five complete runs, and peak VRAM at K = 8. carpet and tubes use no masking.")
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    xs = np.arange(len(units))
    for j, w in enumerate(("cpu", "gpu")):
        v = [pr["summary"][f"primary_vitb14_448|{w}"]["units"][u] for u in units]
        ax.bar(xs + (j - 0.5) * 0.36, [z["latency_ms_mean"] for z in v], 0.34, yerr=[z["latency_ms_std_between_runs"] for z in v], capsize=2,
               error_kw={"lw": 0.8}, color=CAT[1 - j], label=f"Masking on the {w.upper()}")
    ax.axhline(250, color=INK_MUTED, lw=0.8, ls="--")
    ax.text(len(units) - 0.5, 250, "250 ms", va="bottom", ha="right", fontsize=7, color=INK_MUTED)
    ax.set_xticks(xs, [name(u).replace(", ", "\n") for u in units])
    ax.set_ylabel("Latency per image (ms)")
    ax.legend(frameon=False)
    fig.tight_layout()
    figure(fig, "gpu_masking_latency", "Primary system: latency with masking on the CPU and on the GPU. Mean and standard deviation between five runs.")

    # ------------------------------------------------------------------ P4-7
    tb = read_json(FU / "tile_brightness" / "summary.json")
    d, t = tb["descriptive"], list(tb["tests"]["tests"].items())
    md.append("# 4. Score mismatch between the two views of foveation (P4-7)\n")
    table([["Seam step added by the fusion (normalized score units)" if i == 0 else "AUPRO, level-matched minus max fusion (points)", v["n"],
            f"{v['median_diff']:+.2f}", f"[{v['ci95_median_diff'][0]:+.2f}, {v['ci95_median_diff'][1]:+.2f}]", f"{v['rank_biserial']:+.2f}", f"{v['p_holm']:.2g}"]
           for i, (_, v) in enumerate(t)], ["Test", "Categories", "Median", "95% CI", "r", "Holm p"], "tab_tile_tests",
          "Tile-brightness hypothesis on development data (val_normal and synthetic anomalies), B = 8.")
    table([[f"K = {k}", *[f"{v[m]:.1f}" for m in ("coarse", "max", "matched", "fine")]] for k, v in d["mean_aupro_by_k"].items()],
          ["Shots", "448 px only", "Max fusion (plan)", "Level-matched max", "Fine score replaces coarse"], "tab_tile_aupro",
          "AUPRO@0.3 (%) on the synthetic proxy, mean over 27 categories and two seeds. These are not test results.")

    # ------------------------------------------------------------------ task 5.12
    ts = read_json(RESULTS / "threshold_study" / "summary.json")
    agg, cells = ts["aggregate"], ts["cells"]
    tr = ts["settings"]["transfers"]
    md.append("# 5. Threshold rules for four detectors (task 5.12, exploratory)\n")
    table([[RULE[r], *[p1(agg[d][r]["category_error"]) for d in DET], *[p1(agg[d][r]["level_error"]) for d in DET],
            f"{sum(agg[d][r]['n_within_factor_2'] for d in DET)}/{sum(agg[d][r]['n_cells'] for d in DET)}"] for r in RULE],
          ["Rule", *[f"Category error, {v}" for v in DET.values()], *[f"Level error, {v}" for v in DET.values()], "Mean FAR in range"],
          "tab_threshold_rules", "Nine threshold rules: errors in percentage points, mean over six transfers, three targets, K = 2, 4, 8 and five seeds. Category "
          "error: distance to the target for a single category. Level error: distance of the mean over categories. In range: cells (detector, transfer, "
          "target) whose mean FAR is between half and twice the target.")
    table([[RULE[r], *[x for d in DET for x in (p1(np.mean([cells[f"{d}|{s}|{g}|a0.1|{r}"]["mean_far"] for s, g in tr])),
                                              p1(np.mean([cells[f"{d}|{s}|{g}|a0.1|{r}"]["detection_rate"] for s, g in tr])))]] for r in RULE],
          ["Rule", *[f"{v}, {m}" for v in DET.values() for m in ("FAR", "detected")]], "tab_threshold_far_detection",
          "Realized FAR and share of detected anomalous images (%) at the 10% target, mean over six transfers. Detection rates can be compared only "
          "between rules with a similar FAR.")
    tst = {d: ts["tests_category_error_vs_median_iqr"][d]["tests"] for d in DET}
    table([[RULE[r], *[x for d in DET for x in (f"{100 * tst[d][r]['median_diff']:+.1f}", f"{tst[d][r]['p_holm']:.2g}")]] for r in RULE if r != "median_iqr"],
          ["Rule", *[f"{v}, {m}" for v in DET.values() for m in ("diff.", "Holm p")]], "tab_threshold_tests",
          "Category error of each rule minus that of median/IQR: median difference in points (positive: median/IQR is better) and Holm-corrected Wilcoxon p "
          "over 15 (K, seed) pairs. The pairs share categories and images, so p describes the choice of supports only.")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, (d, lab) in zip(axes, DET.items()):
        ax.fill_between([0, 22], [0, 11], [0, 44], color=INK_MUTED, alpha=0.12, lw=0)
        ax.plot([0, 22], [0, 22], color=INK_MUTED, lw=0.8, ls="--")
        for j, r in enumerate(("raw", "median_iqr", "support_t")):
            ax.plot([100 * a for a in ALPHAS], [100 * np.mean([cells[f"{d}|{s}|{g}|a{a}|{r}"]["mean_far"] for s, g in tr]) for a in ALPHAS],
                    color=CAT[(1, 0, 2)[j]], marker="os^"[j], ms=4, lw=1.4, label=RULE[r])
        ax.set(title=lab, xlabel="Target FAR (%)", xticks=[5, 10, 20], xlim=(2, 22), ylim=(0, 60))
    axes[0].set_ylabel("Realized FAR (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    figure(fig, "threshold_rules", "Realized against target FAR for three of the nine rules, mean over six transfers. Dashed: target; gray: half to twice the target. The mean can hide opposite errors "
           "of single transfers: raw WinCLIP+ scores look good here but have the largest category error for that detector.")

    # ------------------------------------------------------------------ task 5.13
    kl = read_json(RESULTS / "threshold_study" / "kshot_limit.json")
    ka, kb, kc = kl["A_observed_vs_ideal"], kl["B_operating_table"], kl["C_oracle"]
    ks = kl["settings"]["shots"]
    md.append("## 5.1 What a threshold from K normal images can achieve (task 5.13, exploratory)\n")
    first = next(iter(DET))
    table([[f"K = {k}, target {100 * a:.0f}%", p1(v["finite_test_only"]), f"{p1(v['ideal_mean'])} [{p1(v['ideal_range95'][0])}, {p1(v['ideal_range95'][1])}]",
            *[p1(w["observed"]) + ("" if w["consistent"] else " *") for d in DET for w in [ka[f"{d}|k{k}|a{a}"]]]]
           for k in ks for a in ALPHAS for v in [ka[f"{first}|k{k}|a{a}"]]],
          ["Setting", "Finite test set only", "Ideal scores [95% range]", *DET.values()], "tab_kshot_ideal",
          "Category error of the t prediction limit (points): observed values against an ideal detector whose normal scores follow one normal distribution, "
          "with the same numbers of test images (2,000 simulated studies). An asterisk marks values above the range.")
    avg = lambda z, k, r, f: p1(np.mean([z[f"{d}|k{k}|a0.1|{r}"][f] for d in DET]))  # noqa: E731
    table([[RULE[r], *[x for k in ks for x in (avg(kb, k, r, "mean_far"), avg(kb, k, r, "p90_far"), avg(kb, k, r, "detection_rate"),
                                              avg(kc, k, r, "oracle_detection_same_far"))]] for r in RULE],
          ["Rule", *[f"K={k} {m}" for k in ks for m in ("FAR", "FAR P90", "detected", "oracle")]], "tab_kshot_operating",
          "Operating table at the 10% target (%), mean over four detectors and six transfers. P90: 90th percentile of the FAR over single cases (transfer, "
          "category, seed). Oracle: detection if every category had a threshold with the same mean FAR; it needs test labels and is a diagnostic only.")
    mt = lambda d, g, f: p1(np.mean([kc[f"{d}|k{k}|a0.1|support_t"]["per_target"][g][f] for k in ks]))  # noqa: E731
    tg = {**DS, "mvtec_ad_2": "MVTec AD 2"}
    table([[lab, *[x for g in tg for x in (mt(d, g, "mean_far"), mt(d, g, "detection"), mt(d, g, "oracle"))]] for d, lab in DET.items()],
          ["Detector", *[f"{v} {m}" for v in tg.values() for m in ("FAR", "detected", "oracle")]], "tab_kshot_targets",
          "The t prediction limit at the 10% target on each dataset (%), mean over K = 2, 4, 8 and five seeds. Oracle as in the previous table.")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    v = [ka[f"{first}|k{k}|a0.1"] for k in ks]
    axes[0].fill_between(ks, [100 * z["ideal_range95"][0] for z in v], [100 * z["ideal_range95"][1] for z in v], color=INK_MUTED, alpha=0.18, lw=0, label="Ideal, 95% range")
    axes[0].plot(ks, [100 * z["ideal_mean"] for z in v], color=INK_MUTED, ls="--", lw=1, label="Ideal, mean")
    for j, (d, lab) in enumerate(DET.items()):
        axes[0].plot(ks, [100 * ka[f"{d}|k{k}|a0.1"]["observed"] for k in ks], color=[*CAT[:3], "#7a4fbf"][j], marker="os^D"[j], ms=4, lw=1.3, label=lab)
    axes[0].set(title="Measured, 10% target", xlabel="Normal images K", ylabel="Category error (points)", ylim=(0, 20), xscale="log")
    axes[0].set_xticks(ks, map(str, ks)), axes[0].minorticks_off()
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left")
    cv = kl["A_theory_curve"]
    for j, a in enumerate(ALPHAS):
        kk = [int(k) for k in cv[f"a{a}"]]
        axes[1].plot(kk, [100 * z["p90_true_far"] for z in cv[f"a{a}"].values()], color=CAT[j], marker="os^"[j], ms=4, lw=1.3, label=f"Target {100 * a:.0f}%")
        axes[1].axhline(100 * a, color=CAT[j], lw=0.7, ls=":")
    axes[1].set(title="Theory for ideal scores", xlabel="Normal images K", ylabel="90th percentile of true FAR (%)", ylim=(0, 60), xscale="log")
    axes[1].set_xticks(kk, map(str, kk)), axes[1].minorticks_off()
    axes[1].legend(frameon=False)
    fig.tight_layout()
    figure(fig, "kshot_limit", "Left: category error of the t limit against the error of an ideal detector. Right: calculated, not measured: the FAR that one in ten "
           "support sets exceeds if normal scores are exactly normal.")

    findings = phase_src(5) / "P5_experiment_findings.md"
    md.append("# 6. Interpretation, limits and text for the manuscript\n\n" + (findings.read_text("utf-8") if findings.exists() else "*Pending.*"))
    src = phase_src(5) / "P5_experiments_report.md"
    atomic_write_text(src, "\n".join(md))
    out = render_markdown("\n".join(md), phase_dir(5) / "P5_experiments_report.docx", title="Phase 5 — New Confirmatory Test and Follow-up Analyses",
                          subtitle="H6 on MVTec AD 2 and accepted proposals P4-3, P4-4, P4-5 and P4-7, and the threshold study", landscape=True, table_font=7.5)
    log.info(f"report {rel(out)}; {len(files)} figure and table files")


if __name__ == "__main__":
    main()
