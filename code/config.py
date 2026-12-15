"""Central configuration: paths, device selection, reproducibility."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------- paths
# Absolute, because Ray Tune changes the working directory inside trials.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("MV_DATA_ROOT", PROJECT_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("MV_RESULTS_DIR", PROJECT_ROOT / "results"))
FIGURES_DIR = RESULTS_DIR / "figures"
RAY_DIR = Path(os.environ.get("MV_RAY_DIR", PROJECT_ROOT / "ray_results"))

for _d in (DATA_ROOT, RESULTS_DIR, FIGURES_DIR, RAY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- task
NUM_CLASSES = 37          # Oxford-IIIT Pet breeds
IMAGE_SIZE = 224
VAL_FRACTION = 0.2        # carved out of the 3,680-image trainval split
SEED = 42

# ImageNet statistics - required when using pretrained weights, and kept
# identical for the random-init runs so part (b) differs in ONE variable only.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def safe_num_workers(requested: int = 4) -> int:
    """Worker processes help on CUDA boxes; on macOS they hurt or hang.

    Outside CUDA, PyTorch uses the `spawn` start method, which re-imports the
    main module in every child. That deadlocks whenever the entry point is not
    an importable file, and even when it works the per-epoch spawn overhead
    exceeds the decode time saved on a dataset this small (~3.7k images).
    Single-process loading is both faster and reliable here.
    """
    if torch.cuda.is_available():
        return requested
    return 0


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
