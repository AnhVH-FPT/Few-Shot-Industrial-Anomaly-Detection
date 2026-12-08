# Fetch the two benchmark datasets from their OFFICIAL sources only.
# MVTec AD requires accepting the license on the MVTec website, so it cannot be scripted:
#   1. Open https://www.mvtec.com/research-teaching/datasets/mvtec-ad , accept CC BY-NC-SA 4.0, download
#      mvtec_anomaly_detection.tar.xz and place it in data/archives/.
# VisA is distributed by Amazon Science (https://github.com/amazon-science/spot-diff#data-download):
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$arch = Join-Path $root "data\archives"
New-Item -ItemType Directory -Force $arch | Out-Null
$visa = Join-Path $arch "VisA_20220922.tar"
if (-not (Test-Path $visa)) {
    Invoke-WebRequest -Uri "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar" -OutFile $visa
}
# Extraction (idempotent):
New-Item -ItemType Directory -Force (Join-Path $root "data\raw\visa"), (Join-Path $root "data\raw\mvtec_ad") | Out-Null
tar -xf $visa -C (Join-Path $root "data\raw\visa")
$mv = Join-Path $arch "mvtec_anomaly_detection.tar.xz"
if (Test-Path $mv) { tar -xf $mv -C (Join-Path $root "data\raw\mvtec_ad") } else { Write-Warning "MVTec AD archive missing; see instructions above." }
Write-Host "Done. Next: python scripts/prepare_datasets.py --auto-resume"
