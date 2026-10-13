"""Reproducibility utilities for AeroTrack experiments.

Controls pseudorandom number generators across Python standard library,
NumPy, and PyTorch to guarantee reproducible detections, tracks, and benchmarks.
"""

from __future__ import annotations

import os
import random
from typing import Any


def set_seed(seed: int = 42, deterministic_torch: bool = False) -> dict[str, Any]:
    """Seed all pseudo-random generators for reproducible experiment execution.

    Args:
        seed: Integer seed value.
        deterministic_torch: If True, configures PyTorch cuDNN for bitwise
            reproducibility (may slightly reduce CUDA throughput).

    Returns:
        dict: Summary of seeded libraries.
    """
    seeded: dict[str, Any] = {
        "seed": seed,
        "python_random": True,
        "os_pythonhashseed": True,
        "numpy": False,
        "torch": False,
        "torch_cuda": False,
        "deterministic_torch": deterministic_torch,
    }

    # 1. Python standard library random & environment hash
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 2. NumPy
    try:
        import numpy as np
        np.random.seed(seed)
        seeded["numpy"] = True
    except ImportError:
        pass

    # 3. PyTorch (CPU & CUDA)
    try:
        import torch
        torch.manual_seed(seed)
        seeded["torch"] = True

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            seeded["torch_cuda"] = True

            if deterministic_torch:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            else:
                # Benchmark enables cuDNN heuristic autotuning for faster fixed-size inference
                torch.backends.cudnn.benchmark = True
    except ImportError:
        pass

    return seeded
