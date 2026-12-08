"""Deterministic seeding and environment fingerprinting."""
from __future__ import annotations

import os
import platform
import random

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def environment_fingerprint() -> dict:
    """Library versions and GPU name, recorded in every result JSON."""
    info: dict = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    except ImportError:
        info["torch"] = None
    return info
