"""Random seed and deterministic execution helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def seed_everything(seed: int, *, deterministic: bool = True) -> dict[str, Any]:
    """Seed Python, NumPy, and PyTorch when available.

    The returned mapping is suitable for run metadata. Setting
    ``PYTHONHASHSEED`` records the intended hash seed for child processes; the
    current interpreter's hash seed is fixed at process startup.
    """

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)

    metadata: dict[str, Any] = {
        "seed": seed,
        "deterministic_requested": deterministic,
        "torch_available": False,
        "cuda_available": False,
    }

    try:
        import torch
    except ImportError:
        return metadata

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic

    metadata["torch_available"] = True
    metadata["cuda_available"] = torch.cuda.is_available()
    # Recent PyTorch exposes a ``TorchVersion`` string subclass that PyYAML's
    # safe dumper does not serialize. Metadata snapshots must remain plain.
    metadata["torch_version"] = str(torch.__version__)
    return metadata
