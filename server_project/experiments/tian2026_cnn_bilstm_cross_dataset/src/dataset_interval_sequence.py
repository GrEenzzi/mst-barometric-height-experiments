"""Build 120-sample six-channel sequences from frozen physical intervals.

Only measurements inside ``(t_a, t_b]`` are used, matching the upstream
causal IMU-segment convention.  Linear interpolation synchronizes gyro onto
the accelerometer time base and then resamples the synchronized signal on a
uniform normalized-time grid.  ``numpy.interp`` holds the nearest in-interval
endpoint value when the grid precedes/follows the first/last synchronized
sample; it never reads a sample outside the interval.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from common import EXPERIMENT_ROOT, IMU_CHANNELS, load_folds, sha256_strings, upstream_root


LENGTH = 120


def _unique_sorted(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time, kind="stable")
    time = time[order]
    values = values[order]
    unique, first, counts = np.unique(time, return_index=True, return_counts=True)
    if len(unique) == len(time):
        return time, values
    merged = np.stack(
        [values[index : index + count].mean(axis=0) for index, count in zip(first, counts)]
    )
    return unique, merged


class SensorStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._sequence: str | None = None
        self._data: dict[str, np.ndarray] | None = None

    def get(self, sequence: str) -> dict[str, np.ndarray]:
        if self._sequence != sequence:
            path = self.root / f"{sequence}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path) as loaded:
                self._data = {name: loaded[name] for name in ("timestamp_s", "values", "valid")}
            self._sequence = sequence
        assert self._data is not None
        return self._data


def interval_sequence(
    store: SensorStore, sequence: str, start_s: float, end_s: float
) -> tuple[np.ndarray | None, str]:
    data = store.get(sequence)
    timestamp = data["timestamp_s"].astype(np.float64, copy=False)
    values = data["values"].astype(np.float64, copy=False)
    valid = data["valid"].astype(bool, copy=False)
    inside = (timestamp > float(start_s)) & (timestamp <= float(end_s))
    acc = inside & valid[:, :3].all(axis=1) & np.isfinite(values[:, :3]).all(axis=1)
    gyro = inside & valid[:, 3:].all(axis=1) & np.isfinite(values[:, 3:]).all(axis=1)
    acc_time, acc_values = _unique_sorted(timestamp[acc], values[acc, :3])
    gyro_time, gyro_values = _unique_sorted(timestamp[gyro], values[gyro, 3:])
    if len(acc_time) < 2 or len(gyro_time) < 2:
        return None, f"insufficient in-interval support: acc={len(acc_time)}, gyro={len(gyro_time)}"

    gyro_on_acc = np.column_stack(
        [np.interp(acc_time, gyro_time, gyro_values[:, channel]) for channel in range(3)]
    )
    synchronized = np.column_stack([acc_values, gyro_on_acc])
    grid = np.linspace(float(start_s), float(end_s), LENGTH, dtype=np.float64)
    resampled = np.column_stack(
        [np.interp(grid, acc_time, synchronized[:, channel]) for channel in range(6)]
    ).astype(np.float32)
    if resampled.shape != (LENGTH, 6) or not np.isfinite(resampled).all():
        return None, "nonfinite or incorrectly shaped resampled sequence"
    return resampled, ""


def _native_duration(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[
        frame["sampling_view"].eq("native")
        & frame["window_kind"].eq("duration")
        & frame["supported"].fillna(False)
    ].copy()
    if selected["window_id"].duplicated().any():
        raise RuntimeError("native physical interval inventory contains duplicates")
    return selected


def collect_advio_inventory() -> pd.DataFrame:
    source = upstream_root() / "experiments/accuracy_upgrade/cache/dev"
    pieces = []
    for fold in range(5):
        for role in ("train", "validation"):
            pieces.append(_native_duration(pd.read_parquet(source / f"fold_{fold}/{role}_windows.parquet")))
    frame = pd.concat(pieces, ignore_index=True)
    consistency = [
        "sequence_id",
        "window_start",
        "window_end",
        "requested_duration_s",
        "delta_h_physics",
        "delta_h_reference",
        "residual_target",
        "train_stride_eligible",
    ]
    for _, group in frame.groupby("window_id"):
        if len(group[consistency].drop_duplicates()) != 1:
            raise RuntimeError("fold copies disagree for one physical interval")
    return (
        frame.drop_duplicates("window_id")
        .sort_values(["sequence_id", "window_start", "requested_duration_s"])
        .reset_index(drop=True)
    )


def build_advio_cache(force: bool = False) -> dict[str, Any]:
    cache_root = EXPERIMENT_ROOT / "cache"
    array_path = cache_root / "advio_interval_sequences.npz"
    meta_path = cache_root / "advio_interval_metadata.parquet"
    invalid_path = cache_root / "advio_invalid_intervals.csv"
    if (array_path.exists() or meta_path.exists()) and not force:
        raise FileExistsError("ADVIO sequence cache already exists")
    frame = collect_advio_inventory()
    store = SensorStore(
        upstream_root() / "experiments/accuracy_upgrade/cache/sensors"
    )
    arrays: list[np.ndarray] = []
    valid_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        sequence, reason = interval_sequence(
            store,
            str(row.sequence_id),
            float(row.window_start),
            float(row.window_end),
        )
        if sequence is None:
            invalid_rows.append(
                {
                    "window_id": row.window_id,
                    "sequence_id": row.sequence_id,
                    "t_a": row.window_start,
                    "t_b": row.window_end,
                    "reason": reason,
                }
            )
            continue
        arrays.append(sequence)
        valid_rows.append(row._asdict())
    cache_root.mkdir(parents=True, exist_ok=True)
    valid = pd.DataFrame(valid_rows)
    valid["cache_index"] = np.arange(len(valid), dtype=np.int64)
    valid.to_parquet(meta_path, index=False)
    np.savez_compressed(array_path, sequences=np.stack(arrays))
    pd.DataFrame(
        invalid_rows,
        columns=["window_id", "sequence_id", "t_a", "t_b", "reason"],
    ).to_csv(invalid_path, index=False)
    return {
        "inventory_intervals": len(frame),
        "valid_intervals": len(valid),
        "invalid_intervals": len(invalid_rows),
        "window_id_sha256": sha256_strings(valid["window_id"].astype(str).tolist()),
    }


def load_advio_cache() -> tuple[pd.DataFrame, np.ndarray]:
    cache_root = EXPERIMENT_ROOT / "cache"
    frame = pd.read_parquet(cache_root / "advio_interval_metadata.parquet")
    with np.load(cache_root / "advio_interval_sequences.npz") as loaded:
        sequences = loaded["sequences"]
    if len(frame) != len(sequences) or not np.array_equal(
        frame["cache_index"].to_numpy(np.int64), np.arange(len(frame))
    ):
        raise RuntimeError("ADVIO metadata/sequence cache mismatch")
    return frame, sequences


def fold_frames(fold_index: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame, _ = load_advio_cache()
    fold = load_folds()[fold_index]
    train = frame.loc[
        frame["sequence_id"].isin(fold["train_groups"])
        & frame["train_stride_eligible"].fillna(False)
    ].copy()
    validation = frame.loc[frame["sequence_id"].isin(fold["validation_groups"])].copy()
    test = frame.loc[
        frame["sequence_id"].isin(fold["test_groups"])
        & frame["requested_duration_s"].eq(16.0)
    ].copy()
    return train, validation, test


@dataclass(frozen=True)
class ChannelNormalizer:
    mean: np.ndarray
    std: np.ndarray
    zero_channels: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        result = (values - self.mean[None, None, :]) / self.std[None, None, :]
        result[..., self.zero_channels] = 0.0
        return result.astype(np.float32)

    @classmethod
    def from_json(cls, path: Path) -> "ChannelNormalizer":
        payload = json.loads(path.read_text())
        return cls(
            np.asarray(payload["mean"], np.float32),
            np.asarray(payload["std_for_transform"], np.float32),
            np.asarray(payload["sigma_below_1e-6"], bool),
        )


class SequenceDataset(Dataset):
    def __init__(
        self, frame: pd.DataFrame, sequences: np.ndarray, normalizer: ChannelNormalizer
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.sequences = normalizer.transform(
            sequences[self.frame["cache_index"].to_numpy(np.int64)]
        )
        self.physics = self.frame["delta_h_physics"].to_numpy(np.float32)
        self.target = self.frame["delta_h_reference"].to_numpy(np.float32)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return (
            torch.from_numpy(self.sequences[index]),
            torch.tensor(self.physics[index]),
            torch.tensor(self.target[index]),
            index,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-advio-cache", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.build_advio_cache:
        parser.error("use --build-advio-cache")
    print(json.dumps(build_advio_cache(force=args.force), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

