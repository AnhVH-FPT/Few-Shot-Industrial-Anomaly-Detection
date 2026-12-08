# Few-Shot Industrial Anomaly Detection

Detects defects in product images from only a few normal images (K = 1, 2, 4 or 8) and sets the alarm threshold without any
defective image. All detectors use frozen pretrained networks; nothing is trained.

## How it works

1. A detector is fitted on the K normal images of a product, the *supports*.
2. Every new image gets an anomaly score. High scores indicate a defect.
3. A threshold rule turns the scores of the supports, and optionally of other products, into an alarm threshold.
4. An image raises an alarm if its score is above the threshold.

## Features

| Detector | Name on the command line | Backbone |
|---|---|---|
| AnomalyDINO | `anomalydino_vits14_agnostic`, `anomalydino_vitb14_agnostic`, `anomalydino_vitl14_agnostic` | DINOv2 |
| PatchCore | `patchcore_wrn50`, `patchcore_wrn50_native` | Wide ResNet-50-2 |
| WinCLIP+ | `winclip_plus` | CLIP ViT-B/16+ |
| SubspaceAD | `subspacead_vitb14`, `subspacead_vitl14` | DINOv2 |
| DuoAD | `duoad_vitb14` | DINOv2 |
| DPLM-AD | `dplmad_vitb14` | DINOv2 |

| Threshold rule | Name in the code | Needs other products |
|---|---|---|
| Largest support score | `support_max` | no |
| Normal quantile | `support_gauss` | no |
| *t* prediction limit | `support_t` | no |
| Quantile of raw scores | `raw` | yes |
| Quantile of normalized scores | `center`, `ratio`, `mean_sd`, `median_mad`, `median_iqr` | yes |

The threshold rules are available for `anomalydino_vitb14_agnostic`, `patchcore_wrn50`, `winclip_plus` and
`subspacead_vitb14`. They need at least two supports.

## Project structure

```
├── configs/
│   ├── data/                 dataset paths, categories, few-shot protocol
│   └── detectors.yaml        datasets, K, seeds and precision of a run
├── data/
│   ├── processed/manifests/  image lists
│   ├── splits/               support images for every K and seed
│   └── weights/              checksums of the pretrained weights
├── scripts/
│   ├── data/                 download and prepare the datasets
│   ├── run_detectors.py      run detectors and measure their accuracy
│   ├── run_thresholds.py     score images, set and evaluate alarm thresholds
│   └── profile_detectors.py  measure time per image and GPU memory
├── src/fsiad/
│   ├── backbones/            frozen feature extractor (DINOv2)
│   ├── detectors/            the detectors
│   ├── thresholds/           threshold rules and calibration
│   ├── metrics/              AUROC, AUPRO, statistics, profiler
│   ├── evaluation/           runners for detectors and thresholds
│   ├── data/                 datasets, image lists, splits
│   └── utils/                paths, configuration, logging, checkpoints
└── tests/                    unit tests
```

Images, weights, results and logs are created locally and are not part of the repository.

## Installation

Python 3.13 and an NVIDIA GPU are recommended. The system was developed with PyTorch 2.11, CUDA 12.8 and 8 GB of GPU memory.

```bash
git clone https://github.com/AnhVH-FPT/Few-Shot-Industrial-Anomaly-Detection.git
cd Few-Shot-Industrial-Anomaly-Detection
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version first. `requirements-lock.txt` lists the exact versions used.

**Pretrained weights.** Place the [DINOv2](https://github.com/facebookresearch/dinov2) code and checkpoints in
`data/weights/torch_hub/` and compare them with `data/weights/SHA256SUMS.txt`.

## Datasets

The images are not included. Please respect the licenses of the publishers.

| Dataset | License | Preparation |
|---|---|---|
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | CC BY-NC-SA 4.0 | download by hand, then `prepare_datasets.py` |
| [VisA](https://github.com/amazon-science/spot-diff) | CC BY 4.0 | download by hand, then `prepare_datasets.py` |
| [MPDD](https://github.com/stepanje/MPDD) | CC BY-NC-SA 4.0 | `download_mpdd.py`, `prepare_mpdd.py` |
| [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) | CC BY-NC-SA 4.0 | `download_mvtec_ad_2.py`, `prepare_mvtec_ad_2.py` |

Extract MVTec AD and VisA to the folders given in `configs/data/paths.yaml`. Then run the scripts in `scripts/data/`, for example:

```bash
python scripts/data/prepare_datasets.py --auto-resume
```

The support images in `data/splits/` are tied to the image lists by SHA-256. They are valid only if the prepared lists are
identical to those in `data/processed/manifests/`.

## Usage

Run all commands from the root folder of the repository.

**Run a detector**

```bash
python scripts/run_detectors.py --methods anomalydino_vitb14_agnostic --datasets mvtec_ad --categories bottle --shots 4 --seeds 42
```

Without options, the script runs all standard detectors with the settings of `configs/detectors.yaml`. The accuracy of every
product is written to `outputs/results/detectors/`.

**Set and evaluate alarm thresholds**

```bash
python scripts/run_thresholds.py --stage score --detectors anomalydino_vitb14_agnostic --auto-resume
python scripts/run_thresholds.py --stage analyze --detectors anomalydino_vitb14_agnostic
```

The first command needs all four datasets and stores the image scores. The second one applies every threshold rule at target
false-alarm rates of 5, 10 and 20% and writes the false-alarm and detection rates to `outputs/results/thresholds/summary.json`.

**Measure speed and memory**

```bash
python scripts/profile_detectors.py --methods anomalydino_vitb14_agnostic
```

`--auto-resume` continues an interrupted run.

**Use a threshold rule in your own code**

```python
from fsiad.thresholds.rules import support_threshold

# score of each support image, computed with a detector fitted on the other supports
support_scores = [0.31, 0.35, 0.29, 0.33]
threshold = support_threshold("support_t", support_scores, alpha=0.10)   # target false-alarm rate of 10%
alarm = new_score > threshold
```

Add `src/` to the Python path for this example.

## Tests

```bash
python -m pytest
```

Tests that need images are skipped while the datasets are missing.

## References

The detectors are implementations of AnomalyDINO (Damm et al., WACV 2025), PatchCore (Roth et al., CVPR 2022), WinCLIP (Jeong
et al., CVPR 2023), SubspaceAD (Lendering et al., 2026), DuoAD (Tang et al., 2026) and DPLM-AD (Liu et al., 2026). They may
differ in details from the original code.
