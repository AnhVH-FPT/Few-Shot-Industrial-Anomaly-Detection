# Alarm Thresholds for Few-Shot Industrial Anomaly Detection

Code, data splits, study plan and results of the article

> Ha Anh Vu: *Setting Alarm Thresholds for New Products from a Few Normal Images: An Evaluation of Few-Shot Industrial
> Anomaly Detectors.*

**Question.** A new product enters the production line. Only K = 1, 2, 4 or 8 normal images exist, and no defective ones.
How well can the alarm threshold of an anomaly detector be set?

**Study.** We compare nine threshold rules for four training-free detectors on four public datasets. One rule is also tested
on MVTec AD 2, with criteria that were fixed before this dataset was downloaded.

| | |
|---|---|
| Detectors | AnomalyDINO, PatchCore, WinCLIP+, SubspaceAD |
| Datasets | MVTec AD, VisA, MPDD, MVTec AD 2 |
| Support sets | K = 1, 2, 4, 8 normal images, five seeds, nested and fixed for all detectors |

## Repository structure

```
├── configs/                  datasets, few-shot protocol, experiment settings
├── data/
│   ├── processed/manifests/  image lists (no images)
│   ├── splits/               fixed support sets
│   └── weights/              checksums of the DINOv2 weights (no weights)
├── scripts/
│   ├── data/                 prepare the datasets
│   ├── benchmark/            run the detectors, accuracy, run time
│   ├── thresholds/           threshold rules and confirmatory test (main part of the article)
│   ├── hypotheses/           further hypotheses, camera shift, blur, darkening
│   ├── alignment/            alignment method that was dropped
│   └── paper/                numbers, tables and figures of the article
├── src/fsiad/                Python package used by the scripts
├── study_plan/               study plan with its amendments and SHA-256 fingerprints
├── outputs/results/          all results as JSON files
└── tests/                    unit tests
```

## Quick start: tables and figures without datasets or a GPU

The stored results are sufficient to compute the numbers, tables and figures of the article:

```bash
pip install -r requirements.txt
python scripts/paper/paper_assets.py
```

The output is written to `outputs/paper/`: figures in `figures/`, LaTeX tables and all values in `generated/`.

These analyses also need only the stored scores:

```bash
python scripts/thresholds/threshold_study.py --stage analyze   # nine threshold rules
python scripts/thresholds/kshot_limit.py                       # ideal scores and operating points
python scripts/thresholds/revision_checks.py                   # additional checks
```

## From the article to the code

| Section | Content | Script |
|---|---|---|
| 4.1 | Image lists and support sets | `scripts/data/prepare_*.py` |
| 4.2 | Design of the confirmatory test | `scripts/thresholds/h6_design_simulation.py`, `freeze_h6_inputs.py` |
| 5.1 | Accuracy of the detectors | `scripts/benchmark/run_baselines.py`, `d1_benchmark.py` |
| 5.2 | Confirmatory test on MVTec AD 2 | `scripts/thresholds/run_h6.py` |
| 5.3 to 5.5 | Nine rules, single products, missed defects | `scripts/thresholds/threshold_study.py`, `kshot_limit.py`, `revision_checks.py` |
| 5.6 | Camera shift, blur, darkening, run time | `scripts/hypotheses/run_shift_crop.py`, `corruption_analysis.py`, `scripts/benchmark/profile_baselines.py` |
| 5.7 | Hypotheses that failed | `scripts/hypotheses/`, `scripts/alignment/` |

## Stored results

| Folder in `outputs/results/` | Content |
|---|---|
| `threshold_study/` | Image scores of the four detectors for every product, K and seed (`units/`); comparison of the rules (`summary.json`) |
| `h6/` | Confirmatory test: thresholds, scores and decision |
| `baselines/` | Accuracy of all detector variants |
| `phase4/`, `phase4_followup/` | Hypotheses H2', H3' and H4', image corruptions, camera shift, background mask on the GPU |
| `hparam_selection/`, `proxy_baselines/` and the files `proxy_*`, `p3_*`, `go_no_go*` | Development and diagnosis of the alignment method |
| `paper_qualitative/` | Image crops and score maps for the photo figure |

A file such as `threshold_study/units/<detector>/<dataset>/k<K>/seed<seed>/<product>.json` contains the scores of the support
images (`ref`), of 16 further normal images if the dataset provides them (`val`), and of the normal and defective test images
(`normal`, `anomalous`).

**Names.** Some files keep the names of the project stages: phase 2 is the benchmark, phase 3 (`p3`) the alignment method, and
phase 4 the hypotheses H2' to H4'. H6 is the confirmatory test.

## Running the experiments

1. **Environment.** Python 3.13 and PyTorch 2.11 with CUDA 12.8. The reference GPU is an NVIDIA RTX 4060 Laptop with 8 GB.
   `requirements-lock.txt` lists the exact versions.
2. **Datasets.** They are not redistributed here; please respect their licenses. Extract MVTec AD and VisA to `data/raw/` as
   described in `configs/data/paths.yaml`. `scripts/data/download_mpdd.py` and `download_mvtec_ad_2.py` fetch the other two.

   | Dataset | License | Source |
   |---|---|---|
   | MVTec AD | CC BY-NC-SA 4.0 | https://www.mvtec.com/research-teaching/datasets/mvtec-ad |
   | VisA | CC BY 4.0 | https://github.com/amazon-science/spot-diff |
   | MPDD | CC BY-NC-SA 4.0 | https://github.com/stepanje/MPDD |
   | MVTec AD 2 | CC BY-NC-SA 4.0 | https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 |

3. **Weights.** Place the [DINOv2](https://github.com/facebookresearch/dinov2) code and checkpoints in
   `data/weights/torch_hub/` and compare them with `data/weights/SHA256SUMS.txt`.
4. **Preparation.** Run `prepare_datasets.py`, `prepare_mpdd.py` and `prepare_mvtec_ad_2.py` in `scripts/data/`. The support
   sets are bound to the image lists by SHA-256 and are valid only if the rebuilt lists are identical.
5. **Experiments.** Run the scripts from the repository root. The first lines of each script describe its purpose, inputs and
   outputs. Long runs continue after an interruption with `--auto-resume`. `run_h6.py` refuses to overwrite the result of the
   confirmatory test.

**Tests.** `python -m pytest`. Tests that need images are skipped while the datasets are missing.

## Acknowledgment of third-party material

The photographs in `outputs/results/paper_qualitative/` come from VisA (Zou et al., ECCV 2022, CC BY 4.0). They were cropped
and resized.

## Use of a large language model

Most of this code was written and run with the programming assistant Claude Code (Anthropic) under the direction of the
author, who takes responsibility for it.
