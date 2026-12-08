# 0. Status of this document

This document is the **frozen research plan and pre-registration** of the study. Its source (`research/reports/phase1_literature_and_design/src/03_research_plan_and_preregistration.md`) and the rendered `.docx` are fingerprinted with SHA-256 in `logs/system/frozen_plans.json` by `scripts/reporting/freeze_plan.py`.

**Amendment v2 (2026-11-30).** Repository reorganization requested by the PI: file locations only (`splits/` → `data/splits/`, `reports/` and `paper/` → `research/`, `configs/selected/` → `configs/experiments/selected/`, scripts grouped by purpose) and alignment of the phase numbering with `RESEARCH_CHECKLIST.docx`. No change to the method, hyper-parameter grids, hypotheses, endpoints, statistical protocol, or Go/No-Go criteria. Any later change is an **amendment**: it receives a dated entry with a justification in `frozen_plans.json`, the original version remains on record, and every result affected by the amendment is labeled as a deviation in reports and in the manuscript. No experiment that touches the locked test sets of MVTec AD [@bergmann2021mvtec] or VisA [@zou2022visa] may be run before this plan is frozen.

All performance statements about the proposed method in this document are hypotheses and carry the label **[UNVERIFIED / PENDING EXECUTION]**. Numbers attributed to other papers are reported values from `literature/curated/extracted_results.json`.

**Decision record (principal investigator, 2026-11-30).**

- **Core method:** proposal P2 — *Align, Don't Augment*: training-free pose canonicalization from bidirectional DINOv2 correspondences, instance separation, and position-aware patch matching — combined with the **region-calibrated score of proposal P1** (distance normalized by local nominal variability, with a dedicated estimator for K = 1).
- **Analysis axis A (P3):** defect-size-stratified evaluation (< 0.1%, 0.1–1%, > 1% of image area) and measured inference cost (latency, peak VRAM) on an NVIDIA RTX 4060 Laptop GPU (8 GB), with a budget-aware foveated-inference comparison.
- **Analysis axis B (P4):** label-free operating-point calibration — support-normalized scores for cross-category threshold transfer and pixel-level false-alarm-area control without a labeled calibration set.
- **Pre-declared pivot:** if the Go/No-Go test of Section 5 fails, the main contribution switches to **P3 + P4**, and P2 is reported as an exploratory (negative or inconclusive) result.

# 1. Problem setting and notation

For a category c, the K-shot support set is S = {x_1, …, x_K} ⊂ official training normals, K ∈ {1, 2, 4, 8}, taken from the nested split files `data/splits/<dataset>/k<K>/seed<seed>.json` for seeds {42, 123, 456, 789, 2026}. A test image x is scored with an image score s(x) and a pixel anomaly map A(x). The backbone is a frozen DINOv2 ViT with patch size 14 [@oquab2024dinov2]: ViT-S/14, ViT-B/14 or ViT-L/14, each with and without register tokens [@darcet2024registers]. Inputs are resized with preserved aspect ratio so that the shorter side equals R ∈ {448, 672} and both sides are multiples of 14, giving a token grid of h × w.

For a block set L, the token at grid position u is f(u) = normalize( (1/|L|) Σ_{l∈L} normalize(f_l(u)) ), where normalize is L2 normalization. All distances are cosine distances d(a, b) = 1 − ⟨a, b⟩ for unit vectors. Every token carries its grid coordinate u ∈ ℝ².

# 2. Formal specification of the proposed method (P2 + P1)

## 2.1 Foreground estimation (used for correspondences and instance separation)

PCA is fitted on all support tokens; the first principal component score z(u) is computed for every token, with its sign chosen so that the mean score of the border ring (outermost token row and column) is negative. The foreground mask is F = {u : z(u) > 0}, followed by a 3 × 3 binary closing on the token grid. The mask is **reliable** if its area fraction lies in [0.05, 0.95] and less than 50% of the border ring is foreground; otherwise all tokens are treated as foreground for that image (this replaces AnomalyDINO's masking test [@damm2025anomalydino]).

## 2.2 Support canonicalization (K ≥ 2)

The first support image in the nested order, x_1, is the **anchor frame**. Each further support x_k is aligned to x_1 with the procedure of Section 2.3, and the coordinates of its tokens are mapped into the anchor frame. If an alignment fails (Section 2.3, step 5), the support keeps the identity transform and its tokens are flagged as *position-unreliable* (they participate only in the position-agnostic score).

## 2.3 Pose canonicalization of a test image

1. **Discrete rotation search over C8.** For θ ∈ {0°, 45°, …, 315°}, the test image is rotated about its center on an expanded square canvas (side equal to the image diagonal, padded with the median border color) and tokens F_θ are extracted. For each support k, the matching score is M(θ, k) = mean over foreground test tokens i of max_j ⟨F_θ(i), F_k(j)⟩. The two best (θ, k) hypotheses are retained.
2. **Bidirectional (mutual) nearest neighbors.** For each hypothesis, a correspondence (i, j) is kept if j is the nearest support token of i and i is the nearest test token of j, both restricted to foreground tokens, and ⟨F_θ(i), F_k(j)⟩ ≥ τ_c. At most M_max = 2,000 correspondences with the highest similarity are kept.
3. **Robust similarity estimation.** A 4-degree-of-freedom similarity transform T(u) = s·R(φ)·u + t is estimated by RANSAC from minimal samples of two correspondences, with inlier threshold δ = 1.5 token units, an adaptive number of iterations targeting 0.999 confidence (capped at 2,000), and the scale constrained to s ∈ [0.8, 1.25] (fixed-distance industrial cameras). The final transform is refitted on all inliers by least squares (Umeyama solution).
4. **Hypothesis selection.** The hypothesis with the largest inlier count is selected; the total transform maps the test frame to the anchor frame (composition of the rotation, T, and the support-to-anchor transform of Section 2.2).
5. **Confidence and fallback.** Alignment confidence is ρ = (number of inliers) / (number of correspondences). If ρ < ρ_min or fewer than 8 inliers remain, alignment is declared failed: the position-aware score is disabled for that image (equivalently γ = 0) and the failure is logged. Use of ρ itself as an anomaly cue is an **exploratory** analysis only and is not part of any confirmatory hypothesis.
6. **Feature-grid warping.** The test token grid is resampled into the anchor frame by inverse mapping with bilinear interpolation of unit tokens followed by renormalization; tokens mapped from outside the valid image area are marked invalid and receive only the position-agnostic score. Re-extracting tokens from the warped *image* (one extra forward pass) is an ablation (Section 6.2).

## 2.4 Instance separation (multi-instance categories)

For VisA *capsules*, *macaroni2* and *candle* (fixed list), instances are the 8-connected components of the reliable foreground mask with at least n_min = 4 tokens. Each test instance is assigned to the support instance with the highest cosine similarity of mean instance tokens, aligned with steps 2–6 restricted to the two instances, and scored independently; the image anomaly map is the union of instance maps (maximum where instances overlap). Background tokens receive the position-agnostic score.

## 2.5 Memory and scores

The memory M contains all support tokens with their anchor-frame coordinates (no rotation augmentation in the proposed method). For a valid, aligned test token p at anchor coordinate u′(p):

- position-agnostic score: s_agn(p) = min_{m∈M} d(p, m), attained at m⋆_agn;
- position-aware score: s_pos(p) = min over {m ∈ M : ‖u(m) − u′(p)‖_∞ ≤ w, m position-reliable} of d(p, m), attained at m⋆_pos (s_pos(p) = s_agn(p) if the window is empty);
- **region calibration (P1):** s_cal(p; m⋆) = d(p, m⋆) / (σ(m⋆) + ε), with ε = 10⁻⁶ and σ defined in Section 2.6;
- **fused patch score:** s(p) = max( s_cal(p; m⋆_agn), γ · s_cal(p; m⋆_pos) ).

The image score is the mean of the top-q% patch scores (q pre-selected, Section 3). The anomaly map is obtained by bilinear upsampling of the patch-score grid to the ground-truth resolution followed by Gaussian smoothing with σ_G = 4 pixels, as in AnomalyDINO [@damm2025anomalydino].

## 2.6 Local nominal scale σ(m)

- **K ≥ 2:** σ(m) is the distance from m to its k_σ-th nearest neighbor among memory tokens that come from **other** support images.
- **K = 1:** σ(m) is the distance from m to its k_σ-th nearest neighbor among tokens of the same image whose grid coordinates satisfy ‖u(m′) − u(m)‖_∞ > r; the exclusion radius r prevents trivial matches between overlapping receptive fields.
- **Robustness:** σ values are clipped to the [5th, 95th] percentile range of σ over the memory of that category and seed.

# 3. Hyper-parameter selection (no test-set access)

The tunable hyper-parameters and their pre-declared grids are:

| Symbol | Meaning | Grid |
|---|---|---|
| L | block set (ViT-S/B: 12 blocks; ViT-L: 24 blocks) | S/B: {12}, {9–12}, {6–12}; L: {24}, {19–24}, {13–24} |
| w | position window (tokens, L∞ radius) | {1, 2, 3, 4} |
| γ | fusion weight of the position-aware score | {0.5, 0.75, 1.0} |
| r | exclusion radius for K = 1 (tokens) | {1, 2, 3} |
| k_σ | neighbor rank defining σ | {1, 3, 5} |
| q | top-q% image aggregation | {0.5, 1, 2} |
| τ_c | minimum correspondence similarity | {0.3, 0.5, 0.7} |
| ρ_min | minimum alignment confidence | {0.05, 0.10, 0.20} |

**Selection data.** Selection uses only (i) support images and (ii) the disjoint `val_normal` pools of the split files, on which a frozen synthetic-anomaly generator (`fsiad.synthetic`, Phase 2) creates labeled pseudo-anomalies of four pre-declared types: component displacement, component rotation (30°–180°), CutPaste-style patch transplantation [@li2021cutpaste], and small-area intensity/texture blobs with areas drawn to cover 0.01%–2% of the image. Generator seeds are fixed per (dataset, category, seed).

**Cross-dataset proxy rule.** The configuration reported on MVTec AD is the one that maximizes the selection objective on the VisA proxy, and vice versa. The selection objective is the mean of I-AUROC and AUPRO@0.3 on the synthetic proxy, averaged over categories, seeds and K ∈ {1, 4}. Ties within 0.1 points are broken toward the simpler setting (smaller w and k_σ, γ = 1.0, L with the fewest blocks). The selected configurations are written to `configs/experiments/selected/<dataset>.yaml` and hashed into `frozen_plans.json` **before** any test-set evaluation of the proposed method.

**Fixed (not tuned):** σ_G = 4, ε = 10⁻⁶, RANSAC δ = 1.5 tokens, M_max = 2,000, scale range [0.8, 1.25], n_min = 4, clipping percentiles [5, 95].

# 4. Hypotheses, endpoints and statistical protocol

## 4.1 Hypotheses

Comparisons are always made at **equal backbone and input resolution**. "Geometry subset" G = {MVTec AD: screw, metal_nut, transistor, cable; VisA: pcb1, pcb2, pcb3, pcb4}. "Geometry-defined defect types" = {transistor/misplaced, metal_nut/flip, cable/cable_swap}.

- **H1 — Overall accuracy and geometric hard cases (confirmatory, primary).** *Primary endpoint:* I-AUROC of the full model (e) versus AnomalyDINO re-run on our splits (a), on G, for each K ∈ {1, 2, 4, 8} and each dataset (8 tests). *Secondary endpoints:* the same comparison against SubspaceAD [@lendering2026subspacead] and PatchCore [@roth2022patchcore]; all-category I-AUROC, P-AUROC and AUPRO@0.3; defect-type AUROC (one defect type against all normal test images) for the geometry-defined defect types. Expected: (e) > (a) on G at K ≤ 2, with the gap shrinking at K = 8 **[UNVERIFIED / PENDING EXECUTION]**.
- **H2 — Micro-defects (P3 analysis).** *Endpoints:* bin-wise AUPRO and P-AUROC for region-area bins < 0.1% and 0.1–1% of the image area, on both datasets. Two comparisons: (e) vs (a) at equal resolution, and foveated inference vs a single full-resolution pass at matched measured latency. Expected improvement in both small bins **[UNVERIFIED / PENDING EXECUTION]**.
- **H3 — Label-free operating points (P4 analysis).** *Endpoints:* (i) across-category standard deviation of the realized image-level false-alarm rate (FAR) at a single transferred threshold, normalized vs raw scores, for target levels α_img ∈ {0.05, 0.10, 0.20}; (ii) realized mean false-alarm area on normal test images vs target α_area ∈ {0.1%, 0.5%, 1%}. *Success criteria:* normalized scores reduce the FAR spread (paired over K and seed); the realized false-alarm area is at most 1.5 · α_area in at least 80% of (category, K) cells with K ≥ 2. K = 1 is reported separately, including infeasible cells **[UNVERIFIED / PENDING EXECUTION]**.
- **H4 — Edge-GPU efficiency.** *Endpoints:* peak allocated VRAM (`torch.cuda.max_memory_allocated`) and per-image latency (batch 1, fp16, after 10 warm-up images, mean over 50 images, excluding disk I/O) on the RTX 4060 Laptop GPU. *Success criteria:* training-free operation; peak VRAM < 4 GB for ViT-B/14 at 448 px with K = 8; latency ≤ 250 ms per image for ViT-S/14 and ViT-B/14 at 448 px **[UNVERIFIED / PENDING EXECUTION]**.
- **H5 — Component contributions (ablation).** *Endpoints:* paired differences between ablation variants (Section 6.2). *Directional claims:* (c) > (b) on G (position-aware scoring is the active ingredient of P2); (d) > (a) on all VisA categories (region calibration helps cluttered scenes); (b) ≈ (a), i.e., alignment alone is not expected to help **[UNVERIFIED / PENDING EXECUTION]**.

## 4.2 Statistical protocol

- **Unit of analysis:** the pair (category, seed) for a fixed dataset, K and metric. On G, each dataset contributes 4 categories × 5 seeds = 20 pairs per K.
- **Descriptive statistics:** mean ± standard deviation over the five seeds of the category-averaged metric, plus per-category means.
- **Test:** two-sided Wilcoxon signed-rank test on paired differences with `zero_method="pratt"`, α = 0.05.
- **Multiplicity:** Holm–Bonferroni correction within each hypothesis family (H1 primary: 8 tests; each secondary block, H2, H3 and H5 form their own families as enumerated in the analysis scripts).
- **Effect sizes:** median paired difference with a 95% percentile bootstrap interval (10,000 resamples, seed 2026) and the matched-pairs rank-biserial correlation.
- **Reporting rule:** a hypothesis is "supported" only if all its pre-declared success criteria hold after correction; partial support is reported as such.

# 5. Go/No-Go decision (Phase 3, Step 3.2)

**Data.** Because the test sets are locked, the pilot uses the development proxy of Section 3 restricted to the geometry categories (screw, metal_nut, transistor, cable, pcb1–pcb4): `val_normal` images (16 per category and seed) plus 16 synthetic **geometric** anomalies per category and seed (component displacement and component rotation only), with K ∈ {1, 2}, ViT-B/14, 448 px, and the configuration selected in Section 3.

**GO if all of the following hold:**

1. Variant (c) (alignment + position-aware score) beats (a) (AnomalyDINO-style kNN) in synthetic-geometric I-AUROC, with Holm-adjusted p < 0.05 on each of the two datasets' proxies for K = 1 and for K = 2 (4 tests);
2. the median paired improvement is at least +1.0 AUROC point in each of those four tests;
3. **no harm:** on the synthetic non-geometric anomalies (blobs and CutPaste) of the same categories, the mean change of (e) relative to (a) is at least −0.5 points.

**NO-GO → pivot.** The main contribution becomes P3 + P4 (foveated inference with defect-size-stratified evaluation, and label-free calibration). P2 is retained as an exploratory module, and its pilot results are reported honestly.

The decision, its inputs and the test statistics are written to `outputs/results/go_no_go.json` and recorded in the checklist before Phase 4 begins.

# 6. Experimental design

## 6.1 Baselines (Phase 2, Step 2.2)

All baselines are run on the same nested splits, seeds, resolutions and metric code:

- PatchCore [@roth2022patchcore] with its original CNN features (classic reference);
- AnomalyDINO [@damm2025anomalydino] with the same DINOv2 backbones as ours, in both its "agnostic" (rotation-augmented) and "no augmentation" modes;
- SubspaceAD [@lendering2026subspacead] at equal backbone size;
- DuoAD [@tang2026duoad], only if official code is available;
- WinCLIP+ [@jeong2023winclip] as a vision–language reference.

Code provenance is checked in Step 2.2 and recorded in `outputs/results/baseline_availability.json`. A baseline without official code is either re-implemented from the paper and labeled "re-implementation", or omitted with the reason logged; it is never silently replaced.

**Reproducibility gates.**

- **Determinism:** re-running any configuration with the same seed must reproduce all metrics to within 10⁻⁶.
- **Published-protocol check:** AnomalyDINO-S at 448 px on MVTec AD at K = 1, run with its own published reference protocol (first k training images, three runs), must reproduce the reported 96.5% I-AUROC [@damm2025anomalydino] within ±1.0 point. This check evaluates a fixed published method and involves no selection.

## 6.2 Ablation variants

| Variant | Components |
|---|---|
| (a) | backbone + position-agnostic kNN, top-q% aggregation (AnomalyDINO-style, no augmentation) |
| (b) | (a) + pose canonicalization only (warp; position-agnostic score) |
| (c) | (b) + position-aware score with fusion |
| (d) | (a) + region calibration (P1) |
| (e) | full model: (c) + region calibration |

Further sensitivity analyses:

- backbones ViT-S/14, ViT-B/14 and ViT-L/14, with and without registers;
- input resolution 448 vs 672 px;
- feature-grid warping vs image re-warping;
- instance separation on vs off for the multi-instance categories;
- rotation augmentation added to (e).

## 6.3 Metric definitions (implemented in `fsiad.metrics`)

- **Image level:** I-AUROC, I-AP and I-F1max.
- **Pixel level:** P-AUROC and AUPRO@0.3 (area under the per-region-overlap curve up to a false-positive rate of 0.3, divided by 0.3 [@bergmann2021mvtec]). Pixel metrics are computed at the **native ground-truth resolution** using 4,096 uniformly spaced score thresholds between the per-category minimum and maximum; unit tests bound the deviation from exact computation.
- **P3 stratification:**
  - regions are 8-connected ground-truth components, binned by area fraction of the image (< 0.1%, 0.1–1%, > 1%);
  - bin-wise AUPRO averages per-region overlap over the regions of a bin, with the false-positive rate computed from all non-defect pixels;
  - bin-wise P-AUROC uses the pixels of that bin's regions as positives and all non-defect pixels as negatives;
  - image-level stratification bins anomalous images by total defect area.
- **P4 calibration:**
  - support-normalized scores s̃ = (s − μ_ref) / τ_ref, where μ_ref is the median and τ_ref the interquartile range of leave-one-reference-out scores (spatial-block scores for K = 1);
  - a split-conformal quantile for image thresholds, which is declared infeasible when ⌈(n + 1)(1 − α)⌉ > n;
  - a conformal-risk-control threshold for the false-alarm area, with loss bound B = 1 and infeasibility declared when 1/(n + 1) > α (in the spirit of [@angelopoulos2021conformal]);
  - realized FAR, miss rate, realized false-alarm area, and across-category FAR spread;
  - all are tested against the limits identified in [@thai2026categories].
- **Efficiency:** latency (mean, standard deviation, median, 95th percentile, images per second) measured with CUDA events, and peak allocated and reserved VRAM, together with an environment fingerprint.

# 7. Phased roadmap (Phases 2–5)

Each step has inputs, outputs, a Definition of Done (DoD), and a gate. Every step is resumable with `--auto-resume`, writes atomically, logs to `logs/system/master.log`, and updates `RESEARCH_CHECKLIST.docx`.

## Phase 2 — Experimental infrastructure and baseline reproduction

**Step 2.1 — Unified metric suite.**
- *Inputs:* manifests and splits from Phase 0.
- *Outputs:* `src/fsiad/metrics/` (core metrics, P3 stratification, P4 calibration, statistics, GPU profiler) and `tests/metrics/test_metrics.py`.
- *DoD:* the histogram AUPRO and P-AUROC agree with exact references within 10⁻³; the conformal routines achieve their nominal risk on exchangeable synthetic data; the Wilcoxon/Holm implementation matches SciPy and textbook examples; the code is compatible with real MVTec AD and VisA mask formats.
- *Gate:* all tests pass.

**Step 2.2 — Baselines on five seeds.**
- *Inputs:* the metric suite; a frozen DINOv2 feature cache (fp16, keyed by backbone, resolution, layers and image hash).
- *Outputs:* `outputs/results/baselines/<method>/<dataset>/k<K>/seed<seed>/metrics.json` and `baseline_availability.json`.
- *DoD:* all five baselines (or documented omissions) × 2 datasets × 4 K × 5 seeds are complete.
- *Gate:* the determinism and published-protocol checks of Section 6.1 pass.

## Phase 3 — Proposed method and Go/No-Go

**Step 3.1 — Modules with unit tests.**
- *Outputs:* `pose_canonicalizer.py`, `instance_matcher.py`, `region_calibrator.py` and `position_aware_scorer.py` under `src/fsiad/models/`.
- *DoD:* on synthetic data, rotations, translations and scales are recovered within 1 token and 3°; the K = 1 σ estimator respects the exclusion radius; the fallback logic is exercised.
- *Gate:* all unit tests pass.

**Step 3.2 — Selection and Go/No-Go pilot.**
- *Outputs:* `configs/experiments/selected/*.yaml` (hashed) and `outputs/results/go_no_go.json`.
- *DoD:* the decision of Section 5 is recorded.
- *Gate:* GO → Phase 4 as planned; NO-GO → pivot to P3 + P4.

## Phase 4 — Confirmatory experiments and analyses

- **Step 4.1 — Full benchmark:** 15 MVTec AD and 12 VisA categories × K ∈ {1, 2, 4, 8} × 5 seeds; H1 tests.
- **Step 4.2 — Ablations and sensitivity analyses** of Section 6.2; H5 tests.
- **Step 4.3 — P3 analysis:** size-stratified tables and the foveated accuracy–latency curve with B ∈ {0, 2, 4, 8, 16} refined tiles; H2 tests.
- **Step 4.4 — P4 analysis:** normalized-score threshold transfer between MVTec AD and VisA, pixel false-alarm-area control, and robustness to blur, illumination and camera-shift corruptions; H3 tests.
- **Step 4.5 — Failure cases and heat maps:** failure-case analysis and qualitative heat maps for hard cases (selected by an automatic rule: the largest per-category losses relative to baseline).

*DoD:* every hypothesis has a JSON result with test statistics and effect sizes, and H4 profiling is complete.

## Phase 5 — Automatic tables and figures, and the manuscript

- `scripts/reporting/make_tables.py` reads `metrics.json` and writes `booktabs` tables.
- `scripts/reporting/make_figures.py` writes vector or 300-DPI figures: architecture diagram, RANSAC correspondences, hard-case heat maps, P3 size curves, and P4 calibration curves.
- Every result number in the manuscript is emitted as a LaTeX macro in `research/paper/generated/results_macros.tex`.
- A manuscript audit gate fails on any hard-coded numeral in the results sections and on any macro whose value differs from its source JSON.
- `scripts/literature/check_citations.py` must pass.

*DoD:* a complete English manuscript in `research/paper/` with a 100% number-to-source cross-check.

**Indicative schedule (one researcher, RTX 4060):** Phase 2: 2–3 weeks; Phase 3: 2–3 weeks; Phase 4: 4–5 weeks; Phase 5: 3–4 weeks **[UNVERIFIED / PENDING EXECUTION]**.

# 8. Threats to validity and mitigations

- **Synthetic-proxy mismatch.** The Go/No-Go test and hyper-parameter selection use synthetic anomalies, which may not represent real geometric defects. Mitigation: the confirmatory H1 test on the locked test sets is decided independently, and pivot criteria are fixed in advance.
- **Benchmark saturation.** MVTec AD I-AUROC is near ceiling. Mitigation: primary endpoints focus on the geometry subset and on stratified metrics.
- **Baseline fidelity.** Mitigation: published-protocol reproduction checks, labeled re-implementations, and identical splits and metric code for every method.
- **Hardware specificity.** Latency depends on the laptop GPU and its power state. Mitigation: report the environment fingerprint, power mode and repeated measurements.
- **Relation to prior work.** Prior work includes training-based registration [@huang2022regad], positional debiasing [@liu2026unlocking] and automatic augmentation selection [@tang2026duoad]. Mitigation: direct comparison where code exists and an explicit discussion of differences.

# 9. Amendment v3 (2026-12-04): synthetic proxy v2 and Go/No-Go fallback

Approved by the PI in chat on 2026-12-04 (accepted proposal P2-9). It amends Sections 3 and 5; Section 9.2 replaces the proxy generator used for selection and for the Go/No-Go.

## 9.1 Reason

The proxy v1.1 validity report (`outputs/results/proxy_validity.json`, Phase 2 task 2.10) found two things:

- The proxy ranks methods like the real benchmarks.
- It barely responds to the geometric effect:
  - On the proxy, AnomalyDINO agnostic minus no-aug is +0.02 to +1.0 points.
  - On real data it is +3.4 to +6.7 points on the MVTec AD pose-sensitive subset, and the sign is opposite on VisA.

The v1.1 geometric anomalies (30–80% displacement, 30–180 degree rotation) are too coarse; they are detected almost perfectly by every method.

## 9.2 Proxy v2 (generator v2.0)

**Changes:**

- **Geometric types, finer and pose-realistic:**
  - `displacement`: shift of 5–20% of the region side.
  - `rotation`: 5–25 degrees.
  - New `part_pose`: a whole-component rigid perturbation (rotation 3–15 degrees, translation 2–8% of the object bounding box) inside the DINOv2-PCA foreground.
- **Non-geometric types:** CutPaste and blob, unchanged from v1.1.
- **Composition and sources:**
  - Per (category, seed): 16 `val_normal` normals, 16 geometric anomalies (cycling over the three geometric types) and 16 non-geometric anomalies.
  - Recipes are hashed; regeneration is byte-identical.
  - Only support and `val_normal` images are read.

**Acceptance criterion (declared before generation; uses no test data):**

- Reference detector: AnomalyDINO-B without augmentation, K = 1, 5 seeds.
- Statistic: the mean geometric-type AUROC on proxy v2, per development dataset (MVTec AD, VisA).
- Proxy v2 is accepted if this statistic lies in [0.70, 0.92] for both datasets: not saturated and not at chance level.
- The generator magnitudes may be adjusted at most twice, on a single pre-declared scale factor applied to every geometric range. Each attempt is logged.
- If no attempt satisfies the criterion, proxy v2 is rejected and Section 9.3 applies.

**Validity reporting.** The Phase 2 rank-agreement analysis is repeated for proxy v2 as a descriptive report only. It is not an acceptance criterion, because it reads baseline test results.

## 9.3 Go/No-Go fallback: cross-dataset transfer (CLAUDE.md §3.2)

This section applies if proxy v2 is rejected. In that case, the Go/No-Go uses this rule:

- Calibration data: the synthetic geometric anomalies of proxy v2 (or v1.1) on the `val_normal` pools of both development datasets.
- Rule: the proposed method must exceed AnomalyDINO-B agnostic on the proxy geometric AUROC by ≥ 1.0 point (paired over (category, seed), one-sided Wilcoxon p < 0.05), with no drop larger than 0.5 points on the non-geometric types.
- MPDD stays a held-out confirmation dataset and is never used for selection or for the Go/No-Go.

A true cross-dataset transfer (select on the labeled test split of dataset A, report on dataset B) is allowed by CLAUDE.md §3.2. However, it would remove dataset A from the confirmatory H1 test. The PI approved keeping the fallback on synthetic data only.

## 9.4 Unchanged

- Hypotheses H1–H5.
- The statistical protocol.
- The splits.
- The locked test sets.
- The NO-GO pivot to P3 + P4.

# 10. Amendment v4 (2026-12-04): DPLM-AD baseline, top-k alignment scoring, offline support rotation, exact coordinate mapping

Accepted proposals P3-pre-1 and P3-pre-2. Frozen on the PI's approval in chat on 2026-12-04 ("Approve, freeze v4"), before any Phase 3 module was run on any data and before any test evaluation of the proposed method.

## 10.0 Reason

The pre-Phase-3 readiness audit (`P3_pre_phase_readiness.md`) found two things:

- **A close competitor.** DPLM-AD (arXiv 2611.35541) is a training-free few-shot method in the same setting. It gains pose robustness by *removing* a positional feature subspace.
- **Alignment ambiguity.** A development-data feasibility probe (`outputs/results/align_feasibility_probe.json`, val_normal only) showed that single-hypothesis alignment is ambiguous for near-rotationally-symmetric objects (metal_nut, hazelnut) and for multi-instance images. The same probe measured a backbone forward pass of about 23 ms (ViT-B/14, 448 px, fp16). The C8 search of Section 2.3, which rotates the *test* image, therefore needs 8 forward passes, which is about 185 ms before any other stage. That is close to the H4 latency bound of 250 ms.

## 10.1 Additional baseline (P3-pre-1)

- **DPLM-AD** is added to the baselines of Section 6.1.
- **Implementation.** No official code was found, so it is a re-implementation from the paper, labeled "re-implementation". It runs at equal backbone and resolution: DINOv2 ViT-B/14 at 448 px, on the same splits, seeds and metric code. A DINOv3 variant is added only if the PI permits the weight download. If added, it is reported as a sensitivity row.
- **Fidelity check.** No published-protocol reproduction check is possible at equal backbone. The re-implementation is validated by unit tests of each stage (probe-based positional subspace, local affine subspaces, graph diffusion) and by a sanity comparison against the paper's own reported trends, labeled as such.
- **Role in the hypotheses.** DPLM-AD becomes a **secondary comparator of H1**, alongside SubspaceAD and PatchCore, in its own Holm family. The H1 primary endpoint (full model vs AnomalyDINO on G) is unchanged.
- **Central analysis.** The contrast "align and keep position" (variant (c)) vs "debias position" (DPLM-AD) on G and MPDD is reported. MPDD remains a held-out confirmation dataset.

## 10.2 Top-k alignment scoring (P3-pre-2)

Section 2.3 retains the two best (θ, k) hypotheses but scores only the one with the most inliers. The amendment changes this:

- Each retained hypothesis h whose confidence ρ_h ≥ ρ_min and whose inlier count is at least 8 yields its own position-aware score s_pos^h(p).
- The position-aware score is s_pos(p) = min over valid h of s_pos^h(p).
- The rationale is that the minimum over plausible poses is the score of the best-explaining normal pose. This handles symmetric objects, for which several poses are equally valid.
- If no hypothesis is valid, the existing fallback of Section 2.3 step 5 applies (γ = 0).
- The number of retained hypotheses stays at 2. ρ_min is selected on the synthetic proxy (Section 3), never on test data.
- Ablation: single-hypothesis vs top-2 scoring is added to Section 6.2 as a sensitivity analysis.

## 10.3 Offline support rotation for the C8 search

- **Default implementation.** The C8 search rotates each *support* image (8 rotations, on the same expanded square canvas) once, offline, and caches the rotated support tokens. The test image is encoded once. Hypothesis (θ, k) then matches the test tokens against support k rotated by −θ.
- The resulting transform is composed exactly as in Section 2.3 step 4.
- The search space, the matching score and the RANSAC procedure are unchanged. The memory cost grows by a factor of 8 for the cached support tokens of the search, while the scoring memory is unchanged.
- **Ablation.** Test-image rotation (the original wording of Section 2.3) is kept as a sensitivity ablation, with its measured latency reported.

## 10.4 Exact coordinate mapping as the default for step 6

Section 2.5 defines the position-aware score through the anchor coordinate u′(p) of each test token p. The default implementation therefore keeps the test tokens on their native grid and maps their coordinates exactly with the estimated transform. It does not resample the test features into the anchor frame.

- A token is valid if u′(p) falls inside the anchor grid.
- This keeps the anomaly map in the test frame, so no inverse warp of the map is needed. It also avoids interpolating unit tokens.
- Feature-grid resampling (the wording of Section 2.3 step 6, implemented as `warp_tokens`) becomes a sensitivity ablation, next to image re-warping.

## 10.5 Unchanged

- Hypotheses H1–H5. H1 only gains a secondary comparator.
- The primary endpoint and the Go/No-Go rule of Sections 5 and 9.
- The statistical protocol.
- The splits.
- The locked test sets.
- Proxy v2.0 at scale 0.4445.
- The NO-GO pivot.

# 11. Amendment v5 (2026-12-06): execution of the NO-GO pivot to P3 + P4

Accepted proposals P3-1, P3-5 and P3-6. Frozen on the PI's approval in chat on 2026-12-06 ("Approve, freeze v5"), after the Go/No-Go decision of Section 5 and before any Phase 4 computation. Sections 11.5 and 11.6 replace Section 4.1 (hypotheses) and the Phase 4 part of Section 7 for all Phase 4 work.

## 11.0 Reason

The Go/No-Go pilot of Section 5 returned **NO-GO** (`outputs/results/go_no_go.json`): variant (c) did not beat (a) on synthetic geometric anomalies in any of the four (dataset, K) tests, and the full model harmed non-geometric anomalies by 4.9–10.0 points. Section 5 pre-declares the consequence: the main contribution switches to P3 + P4, and P2 is reported as an exploratory result. Sections 4.1 and 7 (Phase 4) were written for the P2 + P1 method. This amendment re-states the confirmatory endpoints without that method, so that the pivot stays pre-registered and no endpoint is chosen after seeing the relevant test results.

## 11.1 Disclosure: what has already been computed on the locked test sets

The amendment is written with the following test-set information already on record (Phase 2, task 2.4). It is disclosed so that readers can judge the risk of endpoint choice after the fact.

- **Already computed** for every Phase 2 baseline at 448 px (or the baseline's native resolution), on MVTec AD, VisA and MPDD, K ∈ {1, 2, 4, 8}, five seeds:
  - I-AUROC, I-AP, I-F1max, P-AUROC, AUPRO@0.3;
  - single-pass size-stratified pixel and image metrics (the P3 bins);
  - defect-type AUROC;
  - latency and peak VRAM (`outputs/results/latency_clean.json`).
- **Not computed on any test set for any system:**
  - foveated inference at any budget B, and any single pass at 672 px;
  - the P4 quantities: support-normalized scores, transferred thresholds, realized false-alarm rates and areas;
  - DPLM-AD (re-implementation, amendment v4);
  - any variant of the P2 + P1 method.

The confirmatory contrasts below (H2: foveated vs a 672-px single pass; H3: normalized vs raw thresholds) use only quantities from the second list.

## 11.2 Evaluated systems

- **Primary system: AnomalyDINO ViT-B/14, agnostic mode, 448 px** (`anomalydino_vitb14_agnostic`).
  - It was the primary comparator of H1 in the original plan.
  - It uses the same backbone as all Phase 3 work.
  - It needs no per-category knowledge.
  - It was chosen for this role, not for its test performance. All confirmatory tests use it.
- **Secondary systems, descriptive and in secondary families only:**
  - AnomalyDINO ViT-S/14 (agnostic and no-aug), AnomalyDINO ViT-B/14 no-aug, AnomalyDINO ViT-L/14 agnostic;
  - SubspaceAD ViT-B/14 and ViT-L/14;
  - DuoAD ViT-B/14;
  - PatchCore WRN-50 (448 px and native);
  - WinCLIP+;
  - DPLM-AD ViT-B/14 (accepted P3-6; run on the shared splits with `scripts/experiments/run_baselines.py --methods dplmad_vitb14`, after this amendment is frozen).

## 11.3 Datasets (accepted P3-5)

- **MVTec AD and VisA** carry the confirmatory families.
- **MPDD** becomes the third evaluation dataset, for every system and for the P3 and P4 analyses.
  - Nothing is selected or tuned on it.
  - Its tests form separate confirmation families (Section 11.5), so a result on MPDD can neither rescue nor sink a result on MVTec AD or VisA.
  - Its `val_normal` pool is not used, except as a *target* in the threshold-transfer analysis, where it is never a source.

## 11.4 Foveated inference (P3), fully specified in advance

All constants below are fixed. None is selected on any data.

1. **Coarse pass.** The primary system's standard 448-px pass gives the coarse patch-score grid and the image score.
2. **Fine view.** The image is resized so that its short side is 896 px, keeping the aspect ratio (both sides multiples of 14). It is cut into 224 × 224-px tiles on a regular grid. Edge tiles are shifted inward to stay inside the image and may overlap. A square image gives 16 tiles.
3. **Tile selection.** The B tiles with the highest maximum coarse patch score over their footprint are refined. Ties go to the lower tile index. B ∈ {0, 2, 4, 8, 16}; B = 0 is the coarse pass.
4. **Fine memory.** The K support images are processed in the same way: all tiles at 896 px, with the rotation set of the system's mode. Fine patch score = 1-NN cosine distance to the fine memory.
5. **Scale normalization.** At each scale, patch scores are normalized as (s − μ) / τ:
   - μ and τ are the median and inter-quartile range of leave-one-support-out patch scores at that scale (K ≥ 2);
   - for K = 1, the spatial-block rule of the P4 normalization (Section 6.3) is used.
   - Within a category and seed this is an increasing affine map, so the pixel metrics at B = 0 are unchanged.
6. **Fusion.** Inside refined tiles, the patch score is max(normalized coarse score upsampled to the fine grid, normalized fine score). Elsewhere it is the normalized coarse score. The image score is the unchanged coarse image score. The anomaly map follows Section 2.5: bilinear upsampling to the ground-truth resolution, then Gaussian smoothing with σ_G = 4 px.
7. **Matched latency.** Latency is measured on support and `val_normal` images only, with the H4 protocol.
   - B* is the largest B ∈ {2, 4, 8, 16} whose mean latency does not exceed that of a single 672-px pass of the primary system.
   - If no B qualifies, B* = 2 and the H2 comparison is flagged as latency-unmatched.

## 11.5 Confirmatory hypotheses after the pivot (replace Section 4.1 for Phase 4)

The statistical protocol of Section 4.2 is unchanged:
- unit of analysis (category, seed);
- two-sided Wilcoxon signed-rank test, zero_method "pratt";
- Holm–Bonferroni within each family;
- bootstrap CI of the median difference;
- rank-biserial r.

A hypothesis is supported only if all of its criteria hold after correction.

- **H2′ (micro-defects, P3).**
  - *Contrast:* foveated inference at B* vs a single 672-px pass of the primary system.
  - *Primary endpoint:* bin-wise AUPRO in the bins < 0.1% and 0.1–1%.
  - *Family:* MVTec AD and VisA × K ∈ {1, 2, 4, 8} × 2 bins = 16 tests. Bin-wise P-AUROC forms a secondary family of 16 tests. MPDD forms a confirmation family of 8 tests.
  - (category, seed) pairs with no region in a bin are dropped from that test, and the number of pairs is reported.
  - *Expected:* improvement in both small bins **[UNVERIFIED / PENDING EXECUTION]**.
- **H3′ (label-free operating points, P4).** Unchanged from H3 except for the system and an explicit transfer rule.
  - *Transfer rule:* a single image threshold is set on the source dataset as the (1 − α) quantile of the support-normalized scores of its pooled `val_normal` images (protocol-level use, Section 3.3 of CLAUDE.md). It is applied unchanged to every category of the target dataset. The raw-score control applies the identical procedure to raw scores.
  - *Endpoint (i):* across-category standard deviation of the realized image-level FAR on the target's normal test images, normalized vs raw, paired over (K, seed): 20 pairs per test.
  - *Family:* 2 directions (MVTec AD → VisA, VisA → MVTec AD) × α_img ∈ {0.05, 0.10, 0.20} = 6 tests. MPDD as target, from each source: a confirmation family of 6 tests.
  - *Endpoint (ii):* realized mean false-alarm area vs α_area ∈ {0.1%, 0.5%, 1%}, with the success criterion of Section 4.1. K = 1 is reported separately, including infeasible cells.
  - *Expected:* normalized scores reduce the FAR spread **[UNVERIFIED / PENDING EXECUTION]**.
- **H4′ (edge-GPU efficiency).** Criteria of Section 4.1, for:
  - the primary system;
  - AnomalyDINO ViT-S/14 agnostic;
  - the foveated system at every B.

  The other systems are reported descriptively **[UNVERIFIED / PENDING EXECUTION]**.
- **H1 and H5 are withdrawn as confirmatory hypotheses.** They were defined for the P2 + P1 method. Their place is taken by:
  - **D1 (descriptive benchmark):** all systems × three datasets × K × seeds, with the metrics of Section 6.3. Paired comparisons with the primary system are reported in a secondary family per dataset, with Holm correction, and labeled secondary.
  - **E1 (exploratory, P2 + P1 on the test sets):** variants (a), (b), (c) at γ = 1 and at the selected γ, and (e), with the configurations hashed on 2026-12-05 (`selected_configs.phase3_v1`), on MVTec AD, VisA and MPDD. E1 provides real-data evidence for the negative result of Phase 3 and makes no confirmatory claim.
  - **E2 (exploratory, development data only):** the Phase 3 diagnostics (`p3_diagnostics.json`) and the oracle-alignment experiment (`p3_oracle_alignment.json`, accepted P3-3).

## 11.6 Phase 4 roadmap after the pivot (replaces Section 7, Phase 4)

| Step | Content | Hypothesis |
|---|---|---|
| 4.1 | DPLM-AD on the shared splits; D1 tables for all systems on three datasets | D1 |
| 4.2 | E1: P2 + P1 variants on the test sets (exploratory) | E1 |
| 4.3 | Foveated inference module with unit tests; matched-latency B*; size-stratified evaluation; accuracy–latency curve | H2′ |
| 4.4 | Normalized threshold transfer, pixel false-alarm-area control, corruption robustness (descriptive) | H3′ |
| 4.5 | Edge-GPU profiling on the RTX 4060 | H4′ |
| 4.6 | Failure cases and heat maps (automatic selection rule of Section 7) | — |
| 4.7 | Phase 4 report and review with hypothesis verdicts | — |

`configs/research/phases.yaml` is updated to this table when the amendment is frozen.

## 11.7 Unchanged

- The splits and the locked test sets.
- The statistical protocol of Section 4.2.
- The metric definitions of Section 6.3.
- The reproducibility gates.
- The selected Phase 3 configurations and their hashes; they are used only in E1.
- The rule that every result affected by an amendment is labeled as a deviation.

# 12. Amendment v6 (2026-12-07): confirmatory test of threshold calibration on an unused dataset (H6)

Accepted proposals P4-1 (b) and P4-2. Frozen on the PI's approval in chat on 2026-12-07 (translated from Vietnamese: "Approve all three", covering Phase 4, this amendment and the download), before the new dataset was downloaded. It adds one hypothesis and changes nothing in Sections 1 to 11.

## 12.0 Reason

H2′, H3′ and H4′ are not supported, and these verdicts stay final. A post-hoc analysis of H3′ (Phase 4 report, Table 9) showed that a transferred threshold on support-normalized scores gives a mean false-alarm rate (FAR) closer to its target than a raw threshold in all 12 transfers. This was seen after the test results were known, so it is exploratory. On 2026-12-07 the PI chose to add one confirmatory experiment (translated from Vietnamese: "Direction D: add an experiment"; proposals P4-1 (b) and P4-2).

H6 does not replace or repair H3′. H3′ concerned the spread of the FAR across categories. H6 concerns its mean level.

## 12.1 Disclosure: what is known when this text is written

- The results of all existing transfers between MVTec AD, VisA and MPDD are known and suggested H6.
- The criteria below were chosen with the help of a planning simulation on those results (`scripts/experiments/h6_design_simulation.py`, `outputs/results/h6_design_simulation.json`). It draws 8 categories and 45 normal images per category from the existing targets, 500 times.

| Criterion | Share of draws that meet it |
|---|---|
| Normalized beats raw for **each** source and target level (first idea in P4-2) | 6.8% |
| A: normalized beats raw in the worst case over the two sources | 99.4% |
| B: normalized mean FAR within a factor of 2 of the target | 97.0% (raw scores: 0.0%) |
| B with a factor of 1.5 | 48.8% |
| A and B (factor 2) together | 96.4% |

- The first idea was dropped. With MVTec AD as the source, the raw threshold is sometimes close to the target by coincidence, so a source-by-source comparison mostly tests that coincidence.
- The shares are optimistic. They come from the datasets that suggested the hypothesis, and the two sources use independent category draws. They are not a power guarantee for a new dataset.
- No image and no score of the new dataset has been seen by this project. Published papers on the dataset report accuracy figures, and their abstracts are in the literature corpus. No FAR of our system on it is known.

## 12.2 Dataset

**MVTec AD 2** [@hecklerkram2026mvtec].

| Candidate | Categories | Access and license | Assessment |
|---|---|---|---|
| **MVTec AD 2** | 8 | Direct download, 30.4 GB, CC BY-NC-SA 4.0 | Chosen: industrial, recent, separate normal validation images |
| Real-IAD | 30 | Application by e-mail from an affiliation address | Best number of categories; access and waiting time uncertain |
| MVTec LOCO AD | 5 | 5.71 GB, CC BY-NC-SA 4.0 | Too few categories; logical anomalies are a different task |
| PKU-GoodsAD | 6 | 12.3 GB over category files, GPL-3.0 repository | Unsuitable: each category mixes 57–116 products, so K ≤ 8 supports cannot represent it |

The facts in this table come from the dataset pages and papers read on 2026-12-07. Counts are checked again when the manifest is built.

**Properties that shape the design.**

- Every scene was photographed under at least four lighting conditions. Images of one scene are therefore not independent.
- The training images use regular lighting only. The public test images cover all lighting conditions.
- The private test sets have no public labels. They are not used.
- MVTec AD 2 and MVTec AD come from the same publisher. The objects differ, but similar cameras or procedures cannot be excluded. VisA is the independent source.

**Image sets.**

- *Supports:* K ∈ {1, 2, 4, 8} and the five project seeds, drawn from the official `train` folder with the existing protocol.
- *Primary evaluation set:* all images of the official `validation` folder, plus the normal images of `test_public` with regular lighting. The lighting of the validation images is not stated in the paper and is checked at manifest time. Validation images with other lighting are moved to the lighting-shift set.
- *Lighting-shift set (descriptive only):* the normal images of `test_public` with any other lighting.
- *Anomalous images:* `test_public` with regular lighting, for the secondary endpoints.
- The set membership is written to the manifest and hashed **before any score is computed**. All these images count as locked test data and are read only by `fsiad.evaluation`.
- The `val_normal` pool created by the split protocol is not used for this dataset.

## 12.3 System and thresholds

- **System:** the unchanged primary system, AnomalyDINO ViT-B/14 agnostic at 448 px. Foreground masking is off for all eight categories, as for MPDD, because no official setting exists. Nothing is tuned.
- **Normalization:** the image-level normalizer of H3′, unchanged: median and inter-quartile range of the reference scores from the K supports.
- **Thresholds:** exactly those of H3′. For each source (MVTec AD, VisA), (K, seed) and α ∈ {5%, 10%, 20%}, the split-conformal quantile of the pooled source `val_normal` scores. They are computed from the stored files before the new dataset is scored, and they are hashed.

## 12.4 Hypothesis H6

**Quantity.** For each source, (K, seed) and α, the realized FAR of each category is averaged over the eight categories with equal weight. The *level error* is |mean FAR − α|.

**H6 is supported only if both criteria hold.**

- **A. Better than raw scores when the source is not known to be suitable.** For each α, the worst-case error is the larger level error of the two sources. It is compared between normalized and raw scores over the 20 (K, seed) pairs: two-sided Wilcoxon signed-rank test (pratt), Holm over the 3 values of α. All three tests must be significant in favor of normalization.
- **B. Useful in absolute terms.** The normalized FAR, averaged over the 20 pairs, lies in [α/2, 2α] for both sources and all three α (6 conditions).

**Reported with the verdict:**

- the median difference with its bootstrap interval, and the rank-biserial r;
- a bootstrap interval of the mean FAR over **categories**. The 20 pairs share the same test images and categories, so their p-values describe the choice of supports, not a population of products. The category interval shows that uncertainty.

**Secondary and descriptive, without a confirmatory claim:**

- normalized against raw scores for each source separately;
- results per K and per category, and the FAR spread of H3′;
- the detection rate on anomalous images at the transferred threshold, and I-AUROC. A threshold with a correct FAR is useless if it misses the defects;
- the lighting-shift set. Support normalization cannot correct a lighting change that the supports do not show, so a worse FAR is expected there **[UNVERIFIED / PENDING EXECUTION]**.

**Limits of the claim.** A factor of 2 is a wide tolerance: 20% may become 40%. A supported H6 would mean that the threshold has the right order of magnitude on one further dataset. It would not mean guaranteed FAR control, because the exchangeability assumption of conformal methods does not hold across datasets.

## 12.5 Rules against a second forking path

- One dataset, one run, one verdict. If H6 is not supported, it is reported as not supported, and the paper is written as the evaluation study (direction C).
- No further dataset is added to obtain a different verdict.
- If the download, the manifest check or the image-set rule fails, the problem is reported to the PI before any score is computed.

## 12.6 Steps after approval

1. The PI approves Phase 4, this amendment and the download (done on 2026-12-07).
2. Freeze plan v6.
3. Add the new tasks at the start of Phase 5 in `phases.yaml`: data preparation, then H6.
4. Download to `data/archives/`, record SHA-256, extract as untrusted data, build the manifest and the splits, and audit.
5. Implement the H6 evaluation entry point with unit tests on synthetic scores, and hash the thresholds.
6. Run once, write the JSON verdict, and report to the PI.

Disk: about 30.4 GB for the archive and a similar amount for the extracted images **[UNVERIFIED / PENDING EXECUTION]**; 149 GB are free.

## 12.7 Unchanged

Splits, test results, hypotheses and verdicts of plan v5, the metric suite, and the statistical test.
