"""Shared, read-only helpers for the conditional GUM propagation study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
UPGRADE = PROJECT / ".accuracy_upgrade_edit/experiments/accuracy_upgrade"
CACHE = UPGRADE / "cache"
SENSORS = CACHE / "sensors"
HORIZONS = (2.0, 4.0, 8.0, 16.0)
IMU_CHANNELS = (
    "acc_x_mps2", "acc_y_mps2", "acc_z_mps2",
    "gyro_x_rps", "gyro_y_rps", "gyro_z_rps",
)
R_D = 287.05
T_0 = 288.15
G = 9.80665


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load_native_outer_windows() -> pd.DataFrame:
    pieces = []
    for fold in range(5):
        frame = pd.read_parquet(CACHE / f"final_locked/fold_{fold}/test_features.parquet")
        frame = frame.loc[
            frame["sampling_view"].eq("native")
            & frame["window_kind"].eq("duration")
            & frame["requested_duration_s"].isin(HORIZONS)
        ].copy()
        frame["fold_index"] = fold
        pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True)
    if result["window_id"].duplicated().any():
        raise RuntimeError("outer native windows are not unique")
    return result.sort_values(["fold_index", "sequence_id", "window_start", "requested_duration_s"])


def load_all_dev_windows() -> pd.DataFrame:
    pieces = []
    for fold in range(5):
        for role in ("train", "validation"):
            pieces.append(pd.read_parquet(CACHE / f"dev/fold_{fold}/{role}_windows.parquet"))
    return pd.concat(pieces, ignore_index=True).drop_duplicates(
        ["sequence_id", "window_id", "sampling_view"]
    )


def sensor(sequence: str) -> dict[str, np.ndarray]:
    with np.load(SENSORS / f"{sequence}.npz") as z:
        return {k: z[k] for k in z.files}


def hypsometric(pa, pb, temperature=T_0):
    return -(R_D * temperature / G) * np.log(np.asarray(pb) / np.asarray(pa))


def quantiles(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, float)
    return {
        "median": float(np.median(v)),
        "p05": float(np.quantile(v, 0.05)),
        "p95": float(np.quantile(v, 0.95)),
    }

