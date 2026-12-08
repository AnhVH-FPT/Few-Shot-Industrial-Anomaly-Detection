"""Skip the tests that open images while the datasets are missing."""
from pathlib import Path

import pytest

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NEED_IMAGES = ("test_every_file_exists_and_anomalies_have_masks", "test_visa_mvtec_layout_uses_hardlinks_and_binary_masks",
               "test_real_mask_formats_native_resolution", "test_generator_is_deterministic_and_labels_changes",
               "test_synthesize_uses_the_supplied_foreground")


def pytest_collection_modifyitems(items):
    if not ((RAW / "mvtec_ad").exists() and (RAW / "visa").exists()):
        for item in items:
            if item.name.startswith(NEED_IMAGES):
                item.add_marker(pytest.mark.skip(reason="needs the images of MVTec AD and VisA in data/raw/"))
