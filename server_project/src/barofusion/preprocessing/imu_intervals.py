"""Index native-time IMU intervals without copying sensor subsequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class IMUInterval:
    """A half-open row interval [start_index, end_index) in imu.parquet."""

    start_index: int
    end_index: int
    sample_count: int
    has_accelerometer: bool
    has_gyroscope: bool
    complete: bool


def locate_imu_interval(
    imu: pd.DataFrame,
    previous_event_timestamp_s: float,
    event_timestamp_s: float,
) -> IMUInterval:
    """Map one pressure interval (previous, current] to IMU row indices."""

    if not np.isfinite(previous_event_timestamp_s) or not np.isfinite(
        event_timestamp_s
    ):
        return IMUInterval(0, 0, 0, False, False, False)
    if event_timestamp_s <= previous_event_timestamp_s:
        return IMUInterval(0, 0, 0, False, False, False)
    timestamp = imu["timestamp_s"].to_numpy(float)
    if len(timestamp) and np.any(np.diff(timestamp) < 0):
        raise ValueError("IMU timestamps must be monotonic")
    start = int(np.searchsorted(timestamp, previous_event_timestamp_s, side="right"))
    end = int(np.searchsorted(timestamp, event_timestamp_s, side="right"))
    subset = imu.iloc[start:end]
    has_accelerometer = bool(subset.get("acc_valid", False).fillna(False).any())
    has_gyroscope = bool(subset.get("gyro_valid", False).fillna(False).any())
    covered = bool(
        len(timestamp)
        and previous_event_timestamp_s >= timestamp[0]
        and event_timestamp_s <= timestamp[-1]
    )
    return IMUInterval(
        start_index=start,
        end_index=end,
        sample_count=end - start,
        has_accelerometer=has_accelerometer,
        has_gyroscope=has_gyroscope,
        complete=covered and has_accelerometer and has_gyroscope,
    )


def interval_rows(
    imu: pd.DataFrame, start_index: int, end_index: int
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Return six IMU channels and a per-channel validity mask for one interval."""

    if start_index < 0 or end_index < start_index or end_index > len(imu):
        raise IndexError("IMU half-open interval is outside the source table")
    columns = [
        "acc_x_mps2",
        "acc_y_mps2",
        "acc_z_mps2",
        "gyro_x_rps",
        "gyro_y_rps",
        "gyro_z_rps",
    ]
    values = imu.iloc[start_index:end_index][columns].to_numpy(dtype=np.float32)
    mask = np.isfinite(values)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return values, mask


def event_span_is_contiguous(
    delta_t_s: ArrayLike,
    start_event_index: int,
    end_event_index: int,
    *,
    maximum_gap_s: float,
) -> bool:
    """Check every native pressure increment in (start, end] is valid."""

    delta = np.asarray(delta_t_s, dtype=np.float64)
    if (
        start_event_index < 0
        or end_event_index <= start_event_index
        or end_event_index >= len(delta)
    ):
        return False
    span = delta[start_event_index + 1 : end_event_index + 1]
    return bool(
        len(span)
        and np.isfinite(span).all()
        and np.all(span > 0)
        and np.all(span <= maximum_gap_s)
    )
