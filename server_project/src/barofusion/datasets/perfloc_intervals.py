"""Frozen PerfLoc sparse-supervision interval semantics for Phase 2.5."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_INTERVAL_FIELDS = (
    "dataset_id",
    "scenario_id",
    "building_id",
    "collection_run_id",
    "device_id",
    "start_anchor_id",
    "end_anchor_id",
    "start_timestamp_raw",
    "end_timestamp_raw",
    "start_timestamp_sensor_frame",
    "end_timestamp_sensor_frame",
    "delta_t_s",
    "start_elevation_m",
    "end_elevation_m",
    "delta_height_m",
    "is_adjacent",
    "is_non_overlapping_eval_interval",
    "has_complete_pressure_coverage",
    "has_complete_imu_coverage",
    "pressure_sample_count",
    "imu_sample_count",
    "validity_reason",
)

INTERVAL_FAMILIES = (
    "adjacent_anchor_candidates",
    "adjacent_anchor_intervals",
    "non_overlapping_anchor_intervals",
    "all_valid_anchor_pairs",
)


def _sorted_int64(values: Sequence[int]) -> np.ndarray:
    return np.sort(np.asarray(values, dtype=np.int64))


def sample_count_between(
    timestamps_ms: Sequence[int], start_ms: int, end_ms: int
) -> int:
    """Count native samples in a closed application-clock interval."""

    values = _sorted_int64(timestamps_ms)
    return _sample_count_sorted(values, start_ms, end_ms)


def _sample_count_sorted(
    values: np.ndarray, start_ms: int, end_ms: int
) -> int:
    if not values.size:
        return 0
    left = int(np.searchsorted(values, start_ms, side="left"))
    right = int(np.searchsorted(values, end_ms, side="right"))
    return max(0, right - left)


def has_complete_stream_coverage(
    timestamps_ms: Sequence[int], start_ms: int, end_ms: int
) -> bool:
    """Require stream endpoints to enclose the complete anchor interval."""

    values = _sorted_int64(timestamps_ms)
    return bool(
        values.size
        and values[0] <= start_ms
        and values[-1] >= end_ms
        and _sample_count_sorted(values, start_ms, end_ms) > 0
    )


def _has_complete_sorted(
    values: np.ndarray, start_ms: int, end_ms: int
) -> bool:
    return bool(
        values.size
        and values[0] <= start_ms
        and values[-1] >= end_ms
        and _sample_count_sorted(values, start_ms, end_ms) > 0
    )


def _anchor_id(sensor_file_id: str, dot_index: int) -> str:
    return f"{sensor_file_id}:dot-{dot_index}"


def _validity_reason(
    *,
    delta_t_s: float,
    start_elevation_m: float,
    end_elevation_m: float,
    has_complete_imu_coverage: bool,
    has_barometer: bool,
    has_complete_pressure_coverage: bool,
    pressure_anomaly_count: int,
) -> tuple[bool, str]:
    if not math.isfinite(delta_t_s) or delta_t_s <= 0:
        return False, "invalid_nonpositive_duration"
    if not (
        math.isfinite(start_elevation_m)
        and math.isfinite(end_elevation_m)
    ):
        return False, "invalid_nonfinite_elevation"
    if abs(end_elevation_m - start_elevation_m) <= 1e-9:
        return False, "invalid_zero_height_delta"
    if not has_complete_imu_coverage:
        return False, "invalid_incomplete_imu_coverage"
    if not has_barometer:
        return True, "valid_imu_only_missing_barometer"
    if not has_complete_pressure_coverage:
        return True, "valid_sparse_incomplete_pressure_coverage"
    if pressure_anomaly_count:
        return True, "valid_core_fusion_with_pressure_anomaly"
    return True, "valid_core_fusion"


def build_anchor_pair_report(
    anchors: pd.DataFrame,
    identifiers: Mapping[str, Any],
    *,
    application_origin_ms: int,
    accelerometer_timestamps_ms: Sequence[int],
    gyroscope_timestamps_ms: Sequence[int],
    pressure_timestamps_ms: Sequence[int],
    pressure_anomaly_timestamps_ms: Sequence[int] = (),
) -> pd.DataFrame:
    """Enumerate every ordered anchor pair without treating pairs as IID."""

    required_anchor_columns = {
        "dot_index",
        "application_timestamp_ms",
        "elevation_m",
    }
    missing = sorted(required_anchor_columns - set(anchors.columns))
    if missing:
        raise ValueError(f"Anchor table is missing columns: {missing}")
    ordered = anchors.sort_values(
        "application_timestamp_ms", kind="stable"
    ).reset_index(drop=True)
    if len(ordered) < 2:
        raise ValueError("At least two anchors are required")

    sensor_file_id = str(identifiers["sensor_file_id"])
    collection_run_id = str(identifiers["collection_run_id"])
    device_id = str(identifiers["device_id"])
    accelerometer = _sorted_int64(accelerometer_timestamps_ms)
    gyroscope = _sorted_int64(gyroscope_timestamps_ms)
    pressure = _sorted_int64(pressure_timestamps_ms)
    anomalies = _sorted_int64(pressure_anomaly_timestamps_ms)
    has_barometer = bool(pressure.size)

    rows: list[dict[str, Any]] = []
    for start_position in range(len(ordered) - 1):
        start = ordered.iloc[start_position]
        for end_position in range(start_position + 1, len(ordered)):
            end = ordered.iloc[end_position]
            start_ms = int(start["application_timestamp_ms"])
            end_ms = int(end["application_timestamp_ms"])
            start_elevation = float(start["elevation_m"])
            end_elevation = float(end["elevation_m"])
            delta_t_s = (end_ms - start_ms) * 1e-3

            accelerometer_count = _sample_count_sorted(
                accelerometer, start_ms, end_ms
            )
            gyroscope_count = _sample_count_sorted(
                gyroscope, start_ms, end_ms
            )
            pressure_count = _sample_count_sorted(pressure, start_ms, end_ms)
            anomaly_count = _sample_count_sorted(anomalies, start_ms, end_ms)
            complete_imu = bool(
                _has_complete_sorted(accelerometer, start_ms, end_ms)
                and _has_complete_sorted(gyroscope, start_ms, end_ms)
            )
            complete_pressure = bool(
                has_barometer
                and _has_complete_sorted(pressure, start_ms, end_ms)
            )
            valid, reason = _validity_reason(
                delta_t_s=delta_t_s,
                start_elevation_m=start_elevation,
                end_elevation_m=end_elevation,
                has_complete_imu_coverage=complete_imu,
                has_barometer=has_barometer,
                has_complete_pressure_coverage=complete_pressure,
                pressure_anomaly_count=anomaly_count,
            )
            start_dot_index = int(start["dot_index"])
            end_dot_index = int(end["dot_index"])
            start_anchor_id = _anchor_id(sensor_file_id, start_dot_index)
            end_anchor_id = _anchor_id(sensor_file_id, end_dot_index)
            rows.append(
                {
                    **identifiers,
                    "interval_id": (
                        f"{start_anchor_id}--{end_anchor_id.rsplit(':', 1)[-1]}"
                    ),
                    "start_anchor_position": start_position,
                    "end_anchor_position": end_position,
                    "start_anchor_id": start_anchor_id,
                    "end_anchor_id": end_anchor_id,
                    "start_dot_index": start_dot_index,
                    "end_dot_index": end_dot_index,
                    "start_timestamp_raw": start_ms,
                    "end_timestamp_raw": end_ms,
                    "timestamp_raw_unit": "ms",
                    "timestamp_raw_clock": "unix_epoch_application_clock",
                    "start_timestamp_sensor_frame": (
                        start_ms - application_origin_ms
                    )
                    * 1e-3,
                    "end_timestamp_sensor_frame": (
                        end_ms - application_origin_ms
                    )
                    * 1e-3,
                    "sensor_frame_unit": "s",
                    "sensor_frame_origin_application_timestamp_ms": (
                        application_origin_ms
                    ),
                    "delta_t_s": delta_t_s,
                    "start_elevation_m": start_elevation,
                    "end_elevation_m": end_elevation,
                    "delta_height_m": end_elevation - start_elevation,
                    "is_adjacent": end_position == start_position + 1,
                    "is_non_overlapping_eval_interval": False,
                    "all_valid_anchor_pairs": valid,
                    "has_barometer": has_barometer,
                    "has_complete_pressure_coverage": complete_pressure,
                    "has_complete_imu_coverage": complete_imu,
                    "pressure_sample_count": pressure_count,
                    "accelerometer_sample_count": accelerometer_count,
                    "gyroscope_sample_count": gyroscope_count,
                    "imu_sample_count": (
                        accelerometer_count + gyroscope_count
                    ),
                    "pressure_anomaly_count": anomaly_count,
                    "contains_pressure_anomaly": anomaly_count > 0,
                    "core_fusion_eligible": bool(
                        valid and complete_pressure and has_barometer
                    ),
                    "validity_reason": reason,
                    "split_group_id": collection_run_id,
                    "interval_random_split_allowed": False,
                    "independent_test_sample": False,
                    "height_correlation_group_id": (
                        f"{collection_run_id}:{device_id}"
                    ),
                }
            )

    frame = pd.DataFrame(rows)
    last_selected_end = -1
    selection = frame.index[
        frame["is_adjacent"] & frame["all_valid_anchor_pairs"]
    ]
    for row_index in selection:
        start_position = int(frame.at[row_index, "start_anchor_position"])
        end_position = int(frame.at[row_index, "end_anchor_position"])
        if start_position > last_selected_end:
            frame.at[row_index, "is_non_overlapping_eval_interval"] = True
            last_selected_end = end_position

    def families(row: pd.Series) -> str:
        labels: list[str] = []
        if bool(row["is_adjacent"]):
            labels.append("adjacent_anchor_candidates")
        if bool(row["is_adjacent"] and row["all_valid_anchor_pairs"]):
            labels.append("adjacent_anchor_intervals")
        if bool(row["is_non_overlapping_eval_interval"]):
            labels.append("non_overlapping_anchor_intervals")
        if bool(row["all_valid_anchor_pairs"]):
            labels.append("all_valid_anchor_pairs")
        return ";".join(labels)

    frame["interval_families"] = frame.apply(families, axis=1)
    missing_fields = sorted(set(REQUIRED_INTERVAL_FIELDS) - set(frame.columns))
    if missing_fields:
        raise AssertionError(f"Interval schema fields missing: {missing_fields}")
    return frame


def _distribution_fields(frame: pd.DataFrame) -> dict[str, float | int | bool]:
    delta_t = frame["delta_t_s"].to_numpy(dtype=float)
    delta_h = frame["delta_height_m"].to_numpy(dtype=float)
    absolute_h = np.abs(delta_h)
    return {
        "interval_count": len(frame),
        "valid_anchor_pair_count": int(frame["all_valid_anchor_pairs"].sum()),
        "core_fusion_eligible_count": int(frame["core_fusion_eligible"].sum()),
        "unique_anchor_index_pair_count": int(
            frame[["start_dot_index", "end_dot_index"]]
            .drop_duplicates()
            .shape[0]
        ),
        "delta_t_min_s": float(np.min(delta_t)),
        "delta_t_p05_s": float(np.percentile(delta_t, 5)),
        "delta_t_median_s": float(np.median(delta_t)),
        "delta_t_p95_s": float(np.percentile(delta_t, 95)),
        "delta_t_max_s": float(np.max(delta_t)),
        "delta_height_min_m": float(np.min(delta_h)),
        "delta_height_median_m": float(np.median(delta_h)),
        "delta_height_max_m": float(np.max(delta_h)),
        "abs_delta_height_min_m": float(np.min(absolute_h)),
        "abs_delta_height_median_m": float(np.median(absolute_h)),
        "abs_delta_height_p95_m": float(np.percentile(absolute_h, 95)),
        "abs_delta_height_max_m": float(np.max(absolute_h)),
        "independent_test_sample_assumption": False,
    }


def summarize_interval_report(intervals: pd.DataFrame) -> pd.DataFrame:
    """Summarize overlapping interval families at every grouping level."""

    selectors = {
        "adjacent_anchor_candidates": intervals["is_adjacent"],
        "adjacent_anchor_intervals": (
            intervals["is_adjacent"] & intervals["all_valid_anchor_pairs"]
        ),
        "non_overlapping_anchor_intervals": intervals[
            "is_non_overlapping_eval_interval"
        ],
        "all_valid_anchor_pairs": intervals["all_valid_anchor_pairs"],
    }
    levels = {
        "device": [
            "dataset_id",
            "scenario_id",
            "building_id",
            "collection_run_id",
            "device_id",
        ],
        "collection_run": [
            "dataset_id",
            "scenario_id",
            "building_id",
            "collection_run_id",
        ],
        "scenario": ["dataset_id", "scenario_id", "building_id"],
        "dataset": ["dataset_id"],
    }
    rows: list[dict[str, Any]] = []
    for level_name, group_columns in levels.items():
        grouped = intervals.groupby(group_columns, dropna=False, sort=True)
        for group_key, group in grouped:
            key_values = (
                group_key if isinstance(group_key, tuple) else (group_key,)
            )
            identifiers = dict(zip(group_columns, key_values, strict=True))
            for family in INTERVAL_FAMILIES:
                selected = group.loc[selectors[family].loc[group.index]]
                if selected.empty:
                    continue
                rows.append(
                    {
                        "aggregation_level": level_name,
                        **identifiers,
                        "interval_family": family,
                        "device_count": int(selected["device_id"].nunique()),
                        "split_group_count": int(
                            selected["collection_run_id"].nunique()
                        ),
                        **_distribution_fields(selected),
                    }
                )
    return pd.DataFrame(rows)
