# Alarm thresholds for few-shot industrial anomaly detection

Code, fixed splits, study plan and all image scores for the manuscript
*"Setting Alarm Thresholds for New Products from a Few Normal Images: An Evaluation of Few-Shot Industrial Anomaly
Detectors"* (under preparation).

The study asks how well an alarm threshold can be set for a new product when only K in {1, 2, 4, 8} normal images are
available and no defective image exists. It compares nine threshold rules for four training-free detectors
(AnomalyDINO, PatchCore, WinCLIP+, SubspaceAD) over transfers between MVTec AD, VisA, MPDD and MVTec AD 2, and contains
a confirmatory test on MVTec AD 2 whose criteria were fixed before the dataset was downloaded.

## Contents

| Folder | Content |
|---|---|
| `src/fsiad/` | Python package: data handling, frozen DINOv2 feature extraction, detectors, metrics, threshold rules, evaluation |
| `scripts/` | Command-line entry points: data preparation, experiments, reporting (tables, figures, number audit), QA |
| `configs/` | Dataset paths, few-shot protocol, experiment configurations |
| `tests/` | Unit and governance tests (`python -m pytest`) |
| `data/splits/` | Fixed support sets (nested K = 1, 2, 4, 8; seeds 42, 123, 456, 789, 2026) and validation pools, bound to the manifests by SHA-256 |
| `data/processed/manifests/` | Image lists with labels and relative paths (no images) |
| `data/weights/SHA256SUMS.txt` | Checksums of the pretrained weights used |
| `outputs/results/` | All result files, including the image scores of every detector, product, K and support set |
| `study_plan/` | The study plan with its amendments and the SHA-256 fingerprints of every version (`frozen_plans.json`) |

## Data

The datasets are not redistributed. Download them from their publishers and respect their licenses
(MVTec AD, MPDD and MVTec AD 2: CC BY-NC-SA 4.0; VisA: CC BY 4.0):

- MVTec AD: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- VisA: https://github.com/amazon-science/spot-diff
- MPDD: https://github.com/stepanje/MPDD
- MVTec AD 2: https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2

Place the archives in `data/archives/` and run `python scripts/data/prepare_datasets.py --auto-resume`. The script
rebuilds the manifests; the splits are only valid if the rebuilt manifests have the same SHA-256 as the files in this
repository (`python scripts/qa/check_phase2_readiness.py` checks this).

## Environment

Python 3.13, PyTorch 2.11 with CUDA 12.8 (reference GPU: NVIDIA RTX 4060 Laptop, 8 GB).

```bash
pip install -r requirements.txt          # exact versions of the reference run: requirements-lock.txt
python -m pytest                         # tests that need the datasets are skipped or fail until data/ is prepared
```

DINOv2 weights are loaded from `data/weights/torch_hub/` without network access; obtain them from
https://github.com/facebookresearch/dinov2 and check them against `data/weights/SHA256SUMS.txt`.

## Reproducing the tables and figures

All numbers of the manuscript are computed from `outputs/results/` by

```bash
python scripts/reporting/paper_assets.py      # values, tables and figures
python scripts/reporting/audit_paper.py       # checks that every number in the text has a source
```

The manuscript source itself is not part of this repository until publication.

## Use of a large language model

Most of this code was written and run with the programming assistant Claude Code (Anthropic) under the direction of
the authors, who reviewed the work and take responsibility for it.

## License

To be chosen by the authors before publication.
