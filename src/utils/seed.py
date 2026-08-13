"""Deterministic seeding.

Reproducibility is a stated goal of the POC: the same config must produce the
same synthetic cohort, the same split and (on CPU) the same trained model.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy and PyTorch.

    Args:
        seed: The seed value (42 throughout this project).
        deterministic_torch: Also disable cuDNN autotuning. Harmless on CPU.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:  # torch is optional for the pure-data code paths
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def new_rng(seed: int) -> np.random.Generator:
    """Return an independent NumPy generator (preferred over global state)."""
    return np.random.default_rng(seed)
