"""Shared paths, provenance, hashing, and deterministic execution helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
SEEDS = (260730, 20260731, 314159)
DISPLAY_NAME = "Adapted CNN-BiLSTM coarse–fine baseline (Tian et al., 2026)"
INTERNAL_NAME = "Tian2026-CNNBiLSTM-CF"
IMU_CHANNELS = (
    "acc_x_mps2",
    "acc_y_mps2",
    "acc_z_mps2",
    "gyro_x_rps",
    "gyro_y_rps",
    "gyro_z_rps",
)


def upstream_root() -> Path:
    configured = os.environ.get("TIAN2026_UPSTREAM_ROOT")
    candidates = [
        Path(configured).expanduser() if configured else None,
        WORKSPACE_ROOT,
        WORKSPACE_ROOT / ".accuracy_upgrade_edit",
        Path("/root/autodl-tmp/baro_height_fusion"),
    ]
    for candidate in candidates:
        if candidate is not None and (
            candidate / "experiments/accuracy_upgrade/frozen_final_config.yaml"
        ).is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "cannot locate the frozen accuracy-upgrade repository; set "
        "TIAN2026_UPSTREAM_ROOT"
    )


def load_folds() -> list[dict[str, Any]]:
    path = upstream_root() / "splits/advio_grouped_cv.yaml"
    payload = yaml.safe_load(path.read_text())
    folds = payload["folds"] if isinstance(payload, dict) else payload
    if len(folds) != 5:
        raise RuntimeError("the frozen ADVIO split is not five-fold")
    return folds


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_strings(values: list[str] | tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def checkpoint_path(fold: int, seed: int) -> Path:
    return EXPERIMENT_ROOT / "checkpoints" / f"fold{fold}_seed{seed}.pt"


def normalization_path(fold: int) -> Path:
    return EXPERIMENT_ROOT / "normalization" / f"fold{fold}.json"


def require_frozen() -> None:
    manifest = EXPERIMENT_ROOT / "baseline_freeze_manifest.sha256"
    if not manifest.is_file():
        raise RuntimeError("baseline is not frozen; PerfLoc access is forbidden")
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = EXPERIMENT_ROOT / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"frozen artifact changed or is missing: {relative}")

