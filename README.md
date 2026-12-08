# Alarm thresholds for few-shot industrial anomaly detection

Code, data splits, study plan and results of the article *"Setting Alarm Thresholds for New Products from a Few Normal
Images: An Evaluation of Few-Shot Industrial Anomaly Detectors"* by Ha Anh Vu.

How well can an alarm threshold be set for a new product when only a few normal images (K = 1, 2, 4, 8) and no defective
images exist? We compare nine threshold rules for four training-free detectors (AnomalyDINO, PatchCore, WinCLIP+,
SubspaceAD) on MVTec AD, VisA, MPDD and MVTec AD 2, and test one rule on MVTec AD 2 with criteria that were fixed before
the dataset was downloaded.

## Contents

| Folder | Content |
|---|---|
| `src/fsiad/` | Python package: `baselines` (detectors), `metrics` (accuracy, threshold rules, statistics), `evaluation` (test-set runs), `models` and `synthetic` (the dropped alignment method and its development data), `data`, `backbones`, `utils` |
| `scripts/` | Experiments, grouped by topic (next table) |
| `configs/` | Datasets, few-shot protocol, experiment settings |
| `data/splits/`, `data/processed/manifests/` | Fixed support sets (5 seeds, nested K) and image lists; no images |
| `study_plan/` | The study plan with its amendments, and the SHA-256 fingerprints of all versions |
| `outputs/results/` | All results, including the image scores of every detector, product, K and support set |
| `tests/` | Unit tests |

| Scripts | Part of the article |
|---|---|
| `scripts/data/` | Sect. 4.1: build image lists and support sets, check the datasets |
| `scripts/benchmark/` | Sect. 5.1, 5.6: run the detectors (`run_baselines.py`), accuracy (`d1_benchmark.py`), run time, reproduction of a published result |
| `scripts/thresholds/` | Sect. 5.2: confirmatory test (`run_h6.py`). Sect. 5.3 to 5.5: nine rules (`threshold_study.py`), ideal scores and operating points (`kshot_limit.py`), additional checks (`revision_checks.py`). Sect. 4.2: simulation for the design of the confirmatory test (`h6_design_simulation.py`) |
| `scripts/hypotheses/` | Sect. 5.6 and 5.7: the hypotheses that failed (H2', H3', H4'), camera shift, blur, darkening, background mask on the GPU |
| `scripts/alignment/` | Sect. 5.7: the alignment method that failed the go/no-go test |
| `scripts/paper/` | All numbers, tables and figures of the article |

The study plan, some comments and some result folders refer to the stages of the project: phase 2 is the benchmark, phase 3
the alignment method, and phase 4 the hypotheses H2' to H4'. H6 is the confirmatory test on MVTec AD 2. In the threshold
code, "val_normal" denotes the 16 further normal images of each source product.

## Tables and figures without datasets or a GPU

The stored results are sufficient to compute every number, table and figure of the article:

```bash
pip install -r requirements.txt
python scripts/paper/paper_assets.py          # writes outputs/paper/
```

Besides the figures, `outputs/paper/generated/` then contains LaTeX tables with the values behind them: accuracy
(`tab_accuracy`), confirmatory test (`tab_confirm`, `tab_confirmk`), nine rules (`tab_rules`, `tab_ruletests`), operating
points (`tab_operating`), ideal scores (`tab_ideal`), run time (`tab_latency`), all pre-specified families of tests
(`tab_families`) and the versions of the study plan (`tab_plan`).

The analyses `thresholds/threshold_study.py --stage analyze`, `thresholds/kshot_limit.py` and `thresholds/revision_checks.py`
also need only the stored scores. `run_h6.py` refuses to overwrite the result of the confirmatory test.

## Running the experiments

1. Environment: Python 3.13, PyTorch 2.11 with CUDA 12.8; NVIDIA GPU with 8 GB (reference: RTX 4060 Laptop). The exact
   versions are in `requirements-lock.txt`.
2. Datasets: they are not redistributed. Respect their licenses. Download MVTec AD and VisA from their
   publishers and extract them to `data/raw/` as described in `configs/data/paths.yaml`. `scripts/data/download_mpdd.py` and
   `scripts/data/download_mvtec_ad_2.py` fetch the other two from their publishers.

   | Dataset | License | Source |
   |---|---|---|
   | MVTec AD | CC BY-NC-SA 4.0 | https://www.mvtec.com/research-teaching/datasets/mvtec-ad |
   | VisA | CC BY 4.0 | https://github.com/amazon-science/spot-diff |
   | MPDD | CC BY-NC-SA 4.0 | https://github.com/stepanje/MPDD |
   | MVTec AD 2 | CC BY-NC-SA 4.0 | https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 |

3. Weights: place the DINOv2 code and checkpoints (https://github.com/facebookresearch/dinov2) in `data/weights/torch_hub/`
   and compare them with `data/weights/SHA256SUMS.txt`.
4. Run `python scripts/data/prepare_datasets.py --auto-resume` and the other scripts in `scripts/data/`. The support sets are
   bound to the image lists by SHA-256. If a rebuilt list differs from the one in this repository, the support sets are not valid.
5. Run the scripts from the repository root. Their first lines describe purpose, inputs and outputs. Long runs continue
   after an interruption with `--auto-resume`.

Tests: `python -m pytest`. Tests that need images are skipped while the datasets are missing.

The photographs in `outputs/results/paper_qualitative/` come from VisA (Zou et al., ECCV 2022, CC BY 4.0); they were cropped
and resized.

## Use of a large language model

Most of this code was written and run with the programming assistant Claude Code (Anthropic) under the direction of the
author, who takes responsibility for it.
