"""Training-group-only feature normalization with provenance hashes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

IMU_CHANNELS = (
    "acc_x_mps2",
    "acc_y_mps2",
    "acc_z_mps2",
    "gyro_x_rps",
    "gyro_y_rps",
    "gyro_z_rps",
)
EVENT_FEATURES = (
    "relative_log_pressure",
    "pressure_derivative_pa_s",
    "delta_t_s",
)


@dataclass(frozen=True)
class FeatureStatistic:
    mean: float
    std: float
    count: int


@dataclass(frozen=True)
class NormalizerState:
    """Immutable statistics fit from explicitly named training groups."""

    group_column: str
    train_groups: tuple[str, ...]
    statistics: dict[str, FeatureStatistic]
    fit_event_row_count: int
    fit_imu_row_count: int
    uses_absolute_pressure_statistic: bool
    state_hash: str

    def normalize(self, feature: str, values: ArrayLike) -> NDArray[np.float32]:
        if feature not in self.statistics:
            raise KeyError(f"normalizer has no statistic for {feature}")
        statistic = self.statistics[feature]
        array = np.asarray(values, dtype=np.float64)
        return ((array - statistic.mean) / statistic.std).astype(np.float32)

    def normalize_imu(
        self, values: ArrayLike, validity_mask: ArrayLike
    ) -> NDArray[np.float32]:
        array = np.asarray(values, dtype=np.float32).copy()
        mask = np.asarray(validity_mask, dtype=bool)
        if array.shape != mask.shape or array.shape[-1] != len(IMU_CHANNELS):
            raise ValueError("IMU values/mask must end in six canonical channels")
        for channel_index, channel in enumerate(IMU_CHANNELS):
            valid = mask[..., channel_index]
            array[..., channel_index][valid] = self.normalize(
                channel, array[..., channel_index][valid]
            )
            array[..., channel_index][~valid] = 0.0
        return array

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["statistics"] = {
            key: asdict(value) for key, value in self.statistics.items()
        }
        return payload

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True)
        )

    @classmethod
    def load(cls, path: str | Path) -> "NormalizerState":
        payload = json.loads(Path(path).read_text())
        payload["train_groups"] = tuple(payload["train_groups"])
        payload["statistics"] = {
            key: FeatureStatistic(**value)
            for key, value in payload["statistics"].items()
        }
        return cls(**payload)


def _statistic(values: ArrayLike, *, minimum_std: float) -> FeatureStatistic:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        raise ValueError("cannot fit a feature with no finite training values")
    std = max(float(np.std(array)), minimum_std)
    return FeatureStatistic(float(np.mean(array)), std, int(len(array)))


def fit_training_normalizer(
    events: pd.DataFrame,
    imu_rows: pd.DataFrame,
    *,
    train_groups: list[str] | tuple[str, ...],
    group_column: str = "sequence_id",
    minimum_std: float = 1e-8,
) -> NormalizerState:
    """Fit only rows whose group belongs to train_groups."""

    groups = tuple(sorted(set(map(str, train_groups))))
    if not groups:
        raise ValueError("train_groups cannot be empty")
    if group_column not in events or group_column not in imu_rows:
        raise KeyError(f"missing group column {group_column}")
    event_train = events.loc[events[group_column].astype(str).isin(groups)]
    imu_train = imu_rows.loc[imu_rows[group_column].astype(str).isin(groups)]
    observed_events = set(event_train[group_column].astype(str).unique())
    observed_imu = set(imu_train[group_column].astype(str).unique())
    if observed_events != set(groups) or observed_imu != set(groups):
        missing = set(groups) - (observed_events & observed_imu)
        raise ValueError(f"training groups missing event/IMU rows: {sorted(missing)}")
    statistics = {
        feature: _statistic(event_train[feature], minimum_std=minimum_std)
        for feature in EVENT_FEATURES
    }
    statistics.update(
        {
            channel: _statistic(imu_train[channel], minimum_std=minimum_std)
            for channel in IMU_CHANNELS
        }
    )
    serializable = {
        "group_column": group_column,
        "train_groups": groups,
        "statistics": {
            key: asdict(value) for key, value in sorted(statistics.items())
        },
        "fit_event_row_count": len(event_train),
        "fit_imu_row_count": len(imu_train),
        "uses_absolute_pressure_statistic": False,
    }
    state_hash = hashlib.sha256(
        json.dumps(serializable, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return NormalizerState(
        group_column=group_column,
        train_groups=groups,
        statistics=statistics,
        fit_event_row_count=len(event_train),
        fit_imu_row_count=len(imu_train),
        uses_absolute_pressure_statistic=False,
        state_hash=state_hash,
    )


def fit_normalizer_from_processed(
    events: pd.DataFrame,
    processed_root: str | Path,
    *,
    train_sequence_ids: list[str] | tuple[str, ...],
) -> NormalizerState:
    """Read only training-sequence canonical IMU tables and fit statistics."""

    train = tuple(sorted(set(map(str, train_sequence_ids))))
    selected = events.loc[events["sequence_id"].astype(str).isin(train)]
    paths = (
        selected[["sequence_id", "sequence_relative_path"]]
        .drop_duplicates()
        .sort_values("sequence_id")
    )
    if set(paths["sequence_id"]) != set(train):
        raise ValueError("event index does not contain every requested training sequence")
    frames = []
    root = Path(processed_root)
    for row in paths.itertuples(index=False):
        frame = pd.read_parquet(
            root / row.sequence_relative_path / "imu.parquet",
            columns=list(IMU_CHANNELS),
        )
        frame["sequence_id"] = row.sequence_id
        frames.append(frame)
    imu_rows = pd.concat(frames, ignore_index=True)
    return fit_training_normalizer(
        events,
        imu_rows,
        train_groups=train,
        group_column="sequence_id",
    )


def assert_zero_shot_target_not_fit(
    normalizer: NormalizerState, target_groups: list[str] | tuple[str, ...]
) -> None:
    overlap = set(normalizer.train_groups) & set(map(str, target_groups))
    if overlap:
        raise ValueError(f"zero-shot target groups entered normalizer fit: {sorted(overlap)}")
