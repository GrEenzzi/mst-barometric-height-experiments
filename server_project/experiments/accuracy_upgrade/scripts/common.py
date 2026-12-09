"""Shared paths, hashes, role guards, and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCRIPT_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_ROOT.parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
CONFIG_PATH = EXPERIMENT_ROOT / "configs/base.yaml"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text())
    split_path = PROJECT_ROOT / str(config["frozen_split"])
    observed = sha256_file(split_path)
    expected = str(config["frozen_split_sha256"])
    if observed != expected:
        raise RuntimeError(f"frozen split hash mismatch: {observed} != {expected}")
    return config


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def load_folds(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = load_config() if config is None else config
    split = yaml.safe_load((PROJECT_ROOT / str(config["frozen_split"])).read_text())
    folds = split["folds"]
    if len(folds) != 5:
        raise RuntimeError("the frozen protocol must contain exactly five folds")
    for fold in folds:
        roles = [
            set(map(str, fold[name]))
            for name in ("train_groups", "validation_groups", "test_groups")
        ]
        if any(roles[i] & roles[j] for i in range(3) for j in range(i + 1, 3)):
            raise RuntimeError(f"sequence role overlap in {fold['fold_id']}")
    return folds


def fold_number(fold_id: str) -> int:
    try:
        value = int(str(fold_id).rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"invalid fold id: {fold_id}") from error
    if value not in range(5):
        raise ValueError(f"invalid fold number: {value}")
    return value


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def worker_seed(worker_id: int) -> None:
    import torch

    seed = int(torch.initial_seed() % (2**32))
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))


def require_dev_output(path: str | Path) -> Path:
    destination = Path(path).resolve()
    allowed = (EXPERIMENT_ROOT / "results/dev").resolve()
    if destination != allowed and allowed not in destination.parents:
        raise PermissionError(f"development output must stay under {allowed}")
    return destination


def require_final_lock(*, require_absent_results: bool) -> tuple[Path, str]:
    config_path = EXPERIMENT_ROOT / "frozen_final_config.yaml"
    hash_path = EXPERIMENT_ROOT / "frozen_final_config.sha256"
    if not config_path.is_file() or not hash_path.is_file():
        raise RuntimeError("final configuration is not locked")
    expected = hash_path.read_text().strip().split()[0]
    observed = sha256_file(config_path)
    if observed != expected:
        raise RuntimeError("frozen final configuration hash mismatch")
    final_root = EXPERIMENT_ROOT / "results/final_locked"
    if require_absent_results and final_root.exists():
        entries = list(final_root.iterdir())
        if entries:
            raise FileExistsError(
                "final_locked already contains results; refusing a second final run"
            )
    return config_path, observed


def atomic_lock_file(path: str | Path, content: str) -> None:
    """Create a lock artifact exactly once without overwriting it."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(destination, flags, 0o444)
    try:
        os.write(descriptor, content.encode())
    finally:
        os.close(descriptor)
