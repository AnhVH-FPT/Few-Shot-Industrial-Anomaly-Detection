"""Phase 4 section of build_phase_report.py: figures, tables and Markdown body from the Phase 4 result JSON files.
Every number comes from outputs/results/; nothing is typed by hand."""
from __future__ import annotations

import numpy as np

from fsiad.reporting.figures import CAT, INK_MUTED, apply_style, md_table, save_figure, write_table
from fsiad.utils.atomic_io import read_json
from fsiad.utils.paths import FIGURES, RESULTS, phase_figures, phase_tables, rel

import matplotlib.pyplot as plt  # noqa: E402

DS = {"mvtec_ad": "MVTec AD", "visa": "VisA", "mpdd": "MPDD"}
SYS = {"anomalydino_vits14_agnostic": "AnomalyDINO-S agn.", "anomalydino_vits14_no_aug": "AnomalyDINO-S no-aug",
       "anomalydino_vitb14_agnostic": "AnomalyDINO-B agn. (primary)", "anomalydino_vitb14_no_aug": "AnomalyDINO-B no-aug",
       "subspacead_vitb14": "SubspaceAD-B", "patchcore_wrn50": "PatchCore", "winclip_plus": "WinCLIP+",
       "duoad_vitb14": "DuoAD-B", "dplmad_vitb14": "DPLM-AD-B", "patchcore_wrn50_native": "PatchCore native",
       "subspacead_vitl14": "SubspaceAD-L", "anomalydino_vitl14_agnostic": "AnomalyDINO-L agn."}
VAR = {"a": "(a) agnostic", "c_g1": "(c) P2, γ=1", "c_gsel": "(c) P2, γ sel.", "d": "(d) P1 only",
       "e_g1": "(e) P2+P1, γ=1", "e_gsel": "(e) P2+P1, γ sel."}
SHOTS = (1, 2, 4, 8)
pct = lambda x: 100.0 * x  # noqa: E731
pm = lambda m, s: f"{100 * m:.1f} ± {100 * s:.1f}"  # noqa: E731


def _p(x):
    return f"{x:.2g}" if x >= 1e-3 else f"{x:.1e}"


def build(log) -> tuple[str, list[str]]:
    figs, tabs = phase_figures(4), phase_tables(4)
    apply_style()
    TAB = plt.get_cmap("tab10").colors
    d1 = read_json(RESULTS / "d1_benchmark.json")
    h2 = read_json(RESULTS / "phase4" / "h2_h4_results.json")
    h3 = read_json(RESULTS / "phase4" / "h3_results.json")
    e1 = read_json(RESULTS / "phase4" / "e1_results.json")
    fc = read_json(RESULTS / "phase4" / "failure_cases.json")
    cor = read_json(RESULTS / "phase4" / "corruption_summary.json")
    F, T = [], []

    # ---------------- Figure 1: D1 overview
    core = [m for m in d1["systems"] if m not in d1["sensitivity_systems"]]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    for j, ds in enumerate(DS):
        for r, met in enumerate(("image_auroc", "aupro")):
            ax = axes[r, j]
            for i, m in enumerate(core):
                row = d1["table"][m][ds]
                ax.plot(SHOTS, [pct(row[f"k{k}"]["mean"][met]) for k in SHOTS], marker="o", ms=2.5,
                        lw=1.6 if m == d1["primary_system"] else 0.9, color=TAB[i % 10], label=SYS[m])
            ax.set_xscale("log", base=2)
            ax.set_xticks(SHOTS, [str(k) for k in SHOTS])
            if r == 0:
                ax.set_title(DS[ds])
            if j == 0:
                ax.set_ylabel("I-AUROC (%)" if met == "image_auroc" else "AUPRO@0.3 (%)")
            if r == 1:
                ax.set_xlabel("K (shots)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=5.5, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    F.append(("D1 benchmark: mean over five seeds of the category-averaged metric.", save_figure(fig, figs / "d1_overview")))

    # ---------------- Table 1: D1 at K = 1 and K = 8
    rows = []
    for m in d1["systems"]:
        r = [SYS[m]]
        for ds in DS:
            for k in (1, 8):
                c = d1["table"][m][ds].get(f"k{k}")
                r.append(pm(c["mean"]["image_auroc"], c["std"]["image_auroc"]) + " / " +
                         pm(c["mean"]["aupro"], c["std"]["aupro"]) if c else "-")
        rows.append(r)
    cols = ["System"] + [f"{DS[d]} K={k}" for d in DS for k in (1, 8)]
    T.append(("D1 benchmark, I-AUROC / AUPRO@0.3 (%), mean ± std over five seeds.",
              write_table(rows, cols, tabs / "tab_p4_d1", "D1 descriptive benchmark on the shared splits: I-AUROC / "
                          "AUPRO@0.3 (%), mean ± standard deviation over five seeds of the category-averaged metric.",
                          "tab:p4_d1", align="l" + "r" * (len(cols) - 1)), rows, cols))
    # D1 secondary-test summary
    srows = []
    for ds, fam in d1["secondary_families"].items():
        for m in d1["systems"]:
            if m == d1["primary_system"]:
                continue
            ts = [t for t in fam["tests"].values() if t["system"] == m]
            if ts:
                srows.append([DS[ds], SYS[m], len(ts), sum(t["reject_h0"] and t["median_diff_pts"] > 0 for t in ts),
                              sum(t["reject_h0"] and t["median_diff_pts"] < 0 for t in ts)])
    scols = ["Dataset", "System", "Tests", "Better than primary (Holm)", "Worse than primary (Holm)"]
    T.append(("D1 secondary family (one Holm family per dataset; five metrics x K): number of significant paired "
              "differences against the primary system.",
              write_table(srows, scols, tabs / "tab_p4_d1_secondary", "D1 secondary paired comparisons with the primary "
                          "system (Holm-Bonferroni within each dataset over all systems, K and five metrics).",
                          "tab:p4_d1_secondary", align="llrrr"), srows, scols))

    # ---------------- Figure 2: accuracy-latency curve
    curve = h2["accuracy_latency_curve"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, ds in zip(axes, DS):
        for i, k in enumerate((1, 8)):
            row = curve[ds][f"k{k}"]
            bs = [b for b in row if b.startswith("B")]
            ax.plot([row[b]["latency_ms"] for b in bs], [row[b]["aupro_<0.1%"] for b in bs], marker="o", ms=3,
                    color=TAB[i], label=f"foveated, K={k}")
            for b in bs:
                ax.annotate(b[1:], (row[b]["latency_ms"], row[b]["aupro_<0.1%"]), fontsize=5, xytext=(2, 2),
                            textcoords="offset points")
            ax.scatter([row["single_672"]["latency_ms"]], [row["single_672"]["aupro_<0.1%"]], marker="s", s=14,
                       color=TAB[i], edgecolor="black", lw=0.4, label=f"672 px, K={k}")
        ax.set_title(DS[ds])
        ax.set_xlabel("Mean latency (ms / image)")
    axes[0].set_ylabel("AUPRO, regions < 0.1% (%)")
    axes[0].legend(fontsize=5.5)
    fig.tight_layout()
    F.append((f"Accuracy-latency curve of foveated inference (labels: budget B) against the 672-px single pass; "
              f"micro-defect bin. B* = {h2['B_star']}.", save_figure(fig, figs / "foveation_accuracy_latency")))

    # ---------------- Table 2: H2'
    rows = []
    for fam_key, lab in (("h2_primary_family_aupro", "AUPRO (primary)"), ("h2_secondary_family_pixel_auroc", "P-AUROC (secondary)"),
                         ("h2_mpdd_family_aupro", "AUPRO (MPDD)")):
        for n, t in h2[fam_key]["tests"].items():
            ds, k, b = n.split("|")
            rows.append([lab, DS[ds], k[1:], b, t["n_pairs"], f"{t['mean_foveated']:.1f}", f"{t['mean_672']:.1f}",
                         f"{t['median_diff_pts']:+.2f} [{t['ci95_pts'][0]:+.2f}, {t['ci95_pts'][1]:+.2f}]",
                         f"{t['rank_biserial']:+.2f}", _p(t["p_holm"])])
    cols = ["Family", "Dataset", "K", "Bin", "Pairs", f"Foveated B={h2['B_star']}", "672 px", "Median Δ [95% CI]", "r", "p (Holm)"]
    T.append((f"H2′: foveated inference at B* = {h2['B_star']} vs a single 672-px pass, bin-wise metrics (%).",
              write_table(rows, cols, tabs / "tab_p4_h2", "H2′ (confirmatory): foveated inference at the matched-latency "
                          "budget B* vs a single 672-px pass of the primary system; bin-wise AUPRO and P-AUROC (%), paired "
                          "over (category, seed); two-sided Wilcoxon, Holm within each family.", "tab:p4_h2",
                          align="llllrrrrrr"), rows, cols))

    # ---------------- Figure 3: H3' FAR spread
    fam = {**h3["endpoint_i_main_family"]["tests"], **h3["endpoint_i_mpdd_family"]["tests"]}
    names = list(fam)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [pct(fam[n]["mean_spread_raw"]) for n in names], 0.4, color=TAB[0], label="raw scores")
    ax.bar(x + 0.2, [pct(fam[n]["mean_spread_norm"]) for n in names], 0.4, color=TAB[1], label="support-normalized")
    lab = [n.replace("mvtec_ad", "MVTec").replace("visa", "VisA").replace("mpdd", "MPDD")
           .replace("->", " →\n").replace("|a", "\nα = ") for n in names]
    ax.set_xticks(x, lab, fontsize=5.5)
    ax.set_ylabel("Std. of realized FAR\nacross categories (%)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    F.append(("H3′ endpoint (i): across-category spread of the realized image FAR at one transferred threshold "
              "(mean over 20 (K, seed) pairs).", save_figure(fig, figs / "h3_far_spread")))

    # ---------------- Figure 4: calibration curves (target vs realized FAR; descriptive)
    far = h3["mean_realized_far"]
    alphas = sorted({float(key.split("|")[1][1:]) for key in far})
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True, sharey=True)
    for ax, tr in zip(axes, dict.fromkeys(key.split("|")[0] for key in far), strict=True):
        ax.plot([0, 100], [0, 100], color=INK_MUTED, lw=0.9, ls="--", label="ideal (realized = target)")
        for i, (key, lab3) in enumerate((("far_raw", "raw scores"), ("far_norm", "support-normalized"))):
            y = pct(np.array([[far[f"{tr}|a{a}|k{k}"][key] for k in SHOTS] for a in alphas]))
            ax.fill_between(pct(np.array(alphas)), y.min(1), y.max(1), color=CAT[i], alpha=0.18, lw=0)
            ax.plot(pct(np.array(alphas)), y.mean(1), color=CAT[i], marker="os"[i], ms=4, lw=1.6, label=lab3)
        src, tgt = tr.split("->")
        ax.set_title(f"{DS[src]} → {DS[tgt]}", fontsize=8)
        ax.set_xticks([pct(a) for a in alphas])
        ax.set_xlim(3, 22)
        ax.set_ylim(0, 90)
    axes[0].set_ylabel("Mean realized FAR (%)")
    fig.supxlabel("Target FAR (%)", fontsize=8.5, y=0.13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7)
    F.append(("Calibration curves (descriptive, not the pre-registered endpoint): mean realized image FAR against the target "
              "level at one transferred threshold. Lines: mean over the four values of K; bands: range over K. Each value "
              "averages target categories and five seeds.", save_figure(fig, figs / "h3_calibration_curves")))
    rows = []
    for fk, lab2 in (("endpoint_i_main_family", "main"), ("endpoint_i_mpdd_family", "MPDD")):
        for n, t in h3[fk]["tests"].items():
            d, a = n.split("|")
            rows.append([lab2, d.replace("mvtec_ad", "MVTec AD").replace("visa", "VisA").replace("mpdd", "MPDD"), a[1:],
                         f"{pct(t['mean_spread_raw']):.1f}", f"{pct(t['mean_spread_norm']):.1f}",
                         f"{pct(t['median_raw_minus_norm_spread']):+.2f}", f"{t['rank_biserial']:+.2f}", _p(t["p_holm"])])
    cols = ["Family", "Transfer", "α_img", "Spread raw (%)", "Spread normalized (%)", "Median raw − norm (pts)", "r", "p (Holm)"]
    T.append(("H3′ endpoint (i): FAR spread with raw vs support-normalized scores.",
              write_table(rows, cols, tabs / "tab_p4_h3_spread", "H3′ endpoint (i) (confirmatory): standard deviation "
                          "across target categories of the realized image FAR at one threshold transferred from the "
                          "source dataset's pooled val_normal images; paired over 20 (K, seed) pairs; Holm per family.",
                          "tab:p4_h3", align="lllrrrrr"), rows, cols))
    # endpoint (ii)
    crit = h3["endpoint_ii_per_category_crc"]["criterion"]
    ex = h3["endpoint_ii_exploratory_cross_dataset_crc"]
    rows = []
    for a, v in crit.items():
        rows.append(["per-category CRC (pre-registered)", "-", a[1:], f"{v['n_feasible']}/{v['n_cells_k_ge_2']}",
                     "-", f"{pct(v['fraction_controlled_upper_bound']):.0f}"])
    for n, v in ex.items():
        d, a = n.split("|")
        feas = all(v[f"k{k}"]["feasible"] for k in (2, 4, 8))
        rows.append(["cross-dataset CRC (exploratory)", d.replace("mvtec_ad", "MVTec AD").replace("visa", "VisA").replace("mpdd", "MPDD"),
                     a[1:], "yes" if feas else "no",
                     f"{pct(v['mean_realized_area_k_ge_2']):.3f}" if np.isfinite(v["mean_realized_area_k_ge_2"]) else "-",
                     f"{pct(v['fraction_cells_k_ge_2_within_1.5_alpha']):.0f}"])
    cols = ["Calibration", "Transfer", "α_area", "Feasible", "Mean realized area (%)", "Cells within 1.5 α (%)"]
    T.append(("H3′ endpoint (ii): pixel false-alarm-area control (K ≥ 2).",
              write_table(rows, cols, tabs / "tab_p4_h3_area", "H3′ endpoint (ii): false-alarm-area control by conformal "
                          "risk control. Pre-registered per-category calibration (support units only) and an exploratory "
                          "cross-dataset variant calibrated on the source dataset's pooled val_normal maps.",
                          "tab:p4_h3_area", align="lllrrr"), rows, cols))

    # ---------------- Figure 4 + Table: E1
    fig, axes = plt.subplots(1, len(e1["table"]), figsize=(7.2, 2.6), sharey=True)
    for ax, (blk, tb) in zip(np.atleast_1d(axes), e1["table"].items()):
        for i, v in enumerate(VAR):
            ax.plot(SHOTS, [pct(tb[f"k{k}"]["all"][v]["mean"]["image_auroc"]) for k in SHOTS], marker="o", ms=2.5,
                    color=TAB[i], label=VAR[v])
        cn, ds = blk.split("|")
        ax.set_title(f"{DS[ds]}\n(config of {DS[cn]})", fontsize=7)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SHOTS, [str(k) for k in SHOTS])
        ax.set_xlabel("K")
    np.atleast_1d(axes)[0].set_ylabel("I-AUROC (%)")
    h_, l_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=5.5, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    F.append(("E1 (exploratory): P2 + P1 variants on the locked test sets, all categories.", save_figure(fig, figs / "e1_variants")))
    rows = []
    for blk, tb in e1["table"].items():
        cn, ds = blk.split("|")
        for k in (1, 8):
            for v in VAR:
                c = tb[f"k{k}"]["all"][v]
                g = tb[f"k{k}"]["G"][v]
                t = e1["paired_vs_a"][blk]["tests"].get(f"k{k}|{v}|image_auroc")
                rows.append([DS[ds], DS[cn], k, VAR[v], pm(c["mean"]["image_auroc"], c["std"]["image_auroc"]),
                             pm(g["mean"]["image_auroc"], g["std"]["image_auroc"]), pm(c["mean"]["aupro"], c["std"]["aupro"]),
                             f"{t['median_diff_pts']:+.2f}" if t else "-", _p(t["p_holm"]) if t else "-"])
    cols = ["Dataset", "Config", "K", "Variant", "I-AUROC all", "I-AUROC G", "AUPRO all", "Median Δ vs (a)", "p (Holm)"]
    T.append(("E1 (exploratory): P2 + P1 variants on the test sets (%).",
              write_table(rows, cols, tabs / "tab_p4_e1", "E1 (exploratory): variants of the P2 + P1 method on the "
                          "locked test sets with the configurations hashed before Phase 4; mean ± std over five seeds; "
                          "paired differences against (a), Holm per (configuration, dataset).", "tab:p4_e1",
                          align="lllrrrrrr"), rows, cols))

    # ---------------- Figure 5 + Table: corruption
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    kinds = ("clean", "blur", "dark", "shift")
    for ax, ds in zip(axes, DS):
        for i, k in enumerate((1, 8)):
            ax.bar(np.arange(4) + (i - 0.5) * 0.38, [cor[ds][f"k{k}"][c]["image_auroc"] for c in kinds], 0.38,
                   color=TAB[i], label=f"K={k}")
        ax.set_xticks(range(4), kinds, fontsize=6)
        ax.set_title(DS[ds])
        ax.set_ylim(50, 100)
    axes[0].set_ylabel("I-AUROC (%)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    F.append(("Corruption robustness of the primary system (descriptive).", save_figure(fig, figs / "corruption_robustness")))
    rows = [[DS[ds], k, c, f"{cor[ds][f'k{k}'][c]['image_auroc']:.1f}", f"{cor[ds][f'k{k}'][c]['aupro']:.1f}"]
            for ds in DS for k in (1, 8) for c in kinds]
    cols = ["Dataset", "K", "Condition", "I-AUROC (%)", "AUPRO (%)"]
    T.append(("Corruption robustness of the primary system (descriptive; mean over five seeds).",
              write_table(rows, cols, tabs / "tab_p4_corruption", "Corruption robustness of the primary system "
                          "(descriptive): Gaussian blur, reduced illumination and a small camera shift.",
                          "tab:p4_corruption", align="llrrr"), rows, cols))

    # ---------------- Table: H4'
    rows = []
    for s, v in h2["h4"].items():
        lat = list(v["latency_ms_by_unit"].values())
        vr = [x for u, x in v["peak_vram_gb_by_unit"].items() if u.endswith("k8")]
        rows.append([s, f"{np.mean(lat):.0f}", f"{np.max(lat):.0f}", f"{np.max(vr):.2f}",
                     "yes" if v["latency_criterion_all_units"] else "no", "yes" if v["vram_criterion_all_k8_units"] else "no"])
    cols = ["System", "Mean latency (ms)", "Max unit latency (ms)", "Peak VRAM K=8 (GB)", "≤ 250 ms all units", "< 4 GB"]
    T.append(("H4′: edge-GPU efficiency on the RTX 4060 Laptop GPU (val_normal queries).",
              write_table(rows, cols, tabs / "tab_p4_h4", "H4′: latency (batch 1, fp16, 10 warm-up and 50 timed images, "
                          "CUDA events) and peak allocated VRAM on the RTX 4060 Laptop GPU; eight profiling units.",
                          "tab:p4_h4", align="lrrrrr"), rows, cols))

    # ---------------- post-hoc exploratory diagnostics (scripts/experiments/phase4_posthoc.py)
    ph = read_json(RESULTS / "phase4" / "posthoc_diagnostics.json")
    rows = [[n.split("|")[0].replace("mvtec_ad", "MVTec AD").replace("visa", "VisA").replace("mpdd", "MPDD"), f"{v['alpha']:g}",
             f"{pct(v['mean_far_raw']):.1f}", f"{pct(v['mean_far_norm']):.1f}",
             f"{pct(v['mean_abs_error_raw']):.1f}", f"{pct(v['mean_abs_error_norm']):.1f}"] for n, v in ph["far_calibration"].items()]
    cols = ["Transfer", "α_img", "Mean FAR raw (%)", "Mean FAR normalized (%)", "|FAR − α| raw (pts)", "|FAR − α| normalized (pts)"]
    T.append(("Post-hoc exploratory: calibration of the transferred image threshold.",
              write_table(rows, cols, tabs / "tab_p4_posthoc_far", "Post-hoc exploratory (not pre-registered): mean realized "
                          "image FAR over categories, K and seeds at the transferred threshold, and mean over K of the "
                          "absolute deviation from the target level.", "tab:p4_posthoc_far", align="llrrrr"), rows, cols))
    rows = [[b[1:], v["n_tests"], v["n_foveated_better_holm"], v["n_672_better_holm"]] for b, v in ph["h2_budget_sensitivity"].items()]
    cols = ["B", "Tests", "Foveated better (Holm)", "672 px better (Holm)"]
    T.append(("Post-hoc exploratory: H2′ primary family recomputed at every budget.",
              write_table(rows, cols, tabs / "tab_p4_posthoc_budget", "Post-hoc exploratory: the H2′ primary family "
                          "(bin-wise AUPRO) recomputed at every budget; one Holm family per budget.",
                          "tab:p4_posthoc_budget", align="rrrr"), rows, cols))
    rows = [[*[x.replace("mvtec_ad", "MVTec AD").replace("visa", "VisA") for x in n.split("|")],
             f"{pct(v['top1pct_share_in_band_clean']):.0f}", f"{pct(v['top1pct_share_in_band_shift']):.0f}",
             f"{v['score_ratio_shift_over_clean']:.2f}", f"{v['score_ratio_shift_over_clean_without_band']:.2f}"]
            for n, v in ph["shift_band"].items()]
    cols = ["Dataset", "Category", "Top-1% in band, clean (%)", "Top-1% in band, shift (%)", "Score ratio", "Score ratio without band"]
    T.append(("Post-hoc exploratory: border artifact of the shift corruption (val_normal, K = 8, seed 42).",
              write_table(rows, cols, tabs / "tab_p4_posthoc_shift", "Post-hoc exploratory: share of the score-forming top-1% "
                          "patches inside the reflection-filled border band (about 15% of the area) and ratio of shifted to "
                          "clean image scores, on val_normal images.", "tab:p4_posthoc_shift", align="llrrrr"), rows, cols))

    fc_figs = [{"pdf": str(FIGURES / "phase4" / f"failure_cases_{ds}.pdf"), "png": str(FIGURES / "phase4" / f"failure_cases_{ds}.png")}
               for ds in DS]
    md = ["# 1. Phase summary", "",
          "**Objective.** Execute the post-pivot confirmatory programme of plan v5 (Section 11): the D1 benchmark with "
          "DPLM-AD, the exploratory E1 test evaluation of P2 + P1, foveated inference (H2′), label-free operating points "
          "(H3′), edge-GPU efficiency (H4′), corruption robustness and automatic failure cases.", "",
          f"**Verdicts.** H2′ supported: {h2['h2_supported']}. H3′ endpoint (i) supported: {h3['endpoint_i_supported']}; "
          f"H3′ overall: {h3['supported']}. H4′: " + "; ".join(f"{s} {'supported' if v['supported'] else 'not supported'}"
                                                              for s, v in h2["h4"].items()) + ".", "",
          f"**Reproducibility check.** Foveated B = 0 against the Phase 2 primary-system files: maximum absolute "
          f"difference {h2['reproducibility']['max_abs_diff_B0_vs_phase2_primary']}.", "",
          "# 2. Key results", ""]
    for i, (cap, t, rows_, cols_) in enumerate(T, 1):
        md += [f"**Table {i}. {cap}** (`{rel(t['tex'])}`)", "", md_table(rows_, cols_), ""]
    for cap, f in F:
        md += [f"![{cap}]({rel(f['png'])})", ""]
    for ds, f in zip(DS, fc_figs):
        sel = ", ".join(c["category"] for c in fc["datasets"][ds])
        md += [f"![Automatic failure cases, {DS[ds]} ({sel}): image with ground truth, primary map, foveated map at "
               f"B* and 672-px map.]({rel(f['png'])})", ""]
    md += ["# 3. Artifacts reusable in the paper", ""]
    for _, f in F:
        md.append(f"- Figure: `{rel(f['pdf'])}` (vector) and `{rel(f['png'])}` (300 DPI)")
    for f in fc_figs:
        md.append(f"- Figure: `{rel(f['pdf'])}` (vector) and `{rel(f['png'])}` (300 DPI)")
    for _, t, _, _ in T:
        md.append(f"- Table: `{rel(t['tex'])}` (booktabs) and `{rel(t['csv'])}`")
    files = [rel(x) for _, f in F for x in f.values()] + [rel(x) for f in fc_figs for x in f.values()] + \
            [rel(x) for _, t, _, _ in T for x in t.values()]
    return "\n".join(md), files
