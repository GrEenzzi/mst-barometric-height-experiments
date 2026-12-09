"""Canonical sparse-anchor and index-only interval construction."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from barofusion.preprocessing.timestamps import relative_seconds, require_monotonic


def build_canonical_anchors(
    anchors: pd.DataFrame,
    *,
    sensor_file_id: str,
    application_origin_ms: int,
    sensor_application_start_ms: int,
    sensor_application_end_ms: int,
    boundary_tolerance_ms: float,
    internal_timebase_compatible: bool,
) -> pd.DataFrame:
    """Map PerfLoc Easting/Northing/Elevation directly to canonical XYZ."""

    ordered = anchors.sort_values(
        "application_timestamp_ms", kind="stable"
    ).reset_index(drop=True)
    raw = ordered["application_timestamp_ms"].to_numpy(dtype=np.int64)
    require_monotonic(raw, allow_duplicates=False)
    finite_position = np.isfinite(
        ordered[["easting_m", "northing_m", "elevation_m"]].to_numpy(
            dtype=float
        )
    ).all(axis=1)
    time_compatible = (
        raw >= sensor_application_start_ms - boundary_tolerance_ms
    ) & (raw <= sensor_application_end_ms + boundary_tolerance_ms)
    anchor_valid = (
        finite_position & time_compatible & bool(internal_timebase_compatible)
    )
    result = pd.DataFrame(
        {
            "anchor_index": ordered["dot_index"].astype(np.int32),
            "anchor_id": ordered["dot_index"].map(
                lambda value: f"{sensor_file_id}:dot-{int(value)}"
            ),
            "timestamp_s": relative_seconds(
                raw, origin=application_origin_ms, raw_units_per_second=1000.0
            ),
            "timestamp_raw": raw,
            "timestamp_raw_type": "unix_epoch_application_clock_ms",
            "application_timestamp_raw_ms": raw,
            "dot_timestamp_raw_ms": raw,
            "local_sequence_origin_raw": application_origin_ms,
            "x_m": ordered["easting_m"].astype(float),
            "y_m": ordered["northing_m"].astype(float),
            "z_m": ordered["elevation_m"].astype(float),
            "floor_id": pd.array([pd.NA] * len(ordered), dtype="string"),
            "anchor_source": "perfloc_official_dot_and_scenario_table",
            "anchor_valid": anchor_valid,
            "elevation_valid": np.isfinite(
                ordered["elevation_m"].to_numpy(dtype=float)
            ),
            "within_sensor_application_range": (
                (raw >= sensor_application_start_ms)
                & (raw <= sensor_application_end_ms)
            ),
            "change_in_direction_code": ordered[
                "change_in_direction_code"
            ].astype(np.int16),
            "turn_of_body_code": ordered["turn_of_body_code"].astype(
                np.int16
            ),
            "scenario_notes": ordered["scenario_notes"].astype("string"),
        }
    )
    return result


def _bounds(
    timestamps_s: np.ndarray,
    starts_s: np.ndarray,
    ends_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if timestamps_s.size:
        require_monotonic(timestamps_s, allow_duplicates=True)
        starts = np.searchsorted(timestamps_s, starts_s, side="left")
        ends_exclusive = np.searchsorted(timestamps_s, ends_s, side="right")
        counts = ends_exclusive - starts
        end_indices = np.where(counts > 0, ends_exclusive - 1, -1)
        start_indices = np.where(counts > 0, starts, -1)
        return (
            start_indices.astype(np.int64),
            end_indices.astype(np.int64),
            counts.astype(np.int64),
        )
    size = len(starts_s)
    return (
        np.full(size, -1, dtype=np.int64),
        np.full(size, -1, dtype=np.int64),
        np.zeros(size, dtype=np.int64),
    )


def _interval_type(row: pd.Series) -> str:
    valid = bool(row["all_valid_anchor_pairs"])
    if valid and bool(row["is_non_overlapping_eval_interval"]):
        return "non_overlapping_anchor_interval"
    if valid and bool(row["is_adjacent"]):
        return "adjacent_anchor_interval"
    if valid:
        return "all_valid_anchor_pair"
    if bool(row["is_adjacent"]):
        return "invalid_adjacent_anchor_candidate"
    return "invalid_anchor_pair"


def build_index_only_anchor_intervals(
    intervals: pd.DataFrame,
    *,
    imu_timestamps_s: Sequence[float],
    pressure_timestamps_s: Sequence[float],
    imu_timestamps_raw: Sequence[int] | None = None,
    pressure_timestamps_raw: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Attach native table row bounds without copying any sensor samples."""

    frame = intervals.copy()
    starts = frame["start_timestamp_sensor_frame"].to_numpy(dtype=float)
    ends = frame["end_timestamp_sensor_frame"].to_numpy(dtype=float)
    if imu_timestamps_raw is None:
        imu_values = np.asarray(imu_timestamps_s, dtype=float)
        imu_starts = starts
        imu_ends = ends
    else:
        imu_values = np.asarray(imu_timestamps_raw, dtype=np.int64)
        imu_starts = frame["start_timestamp_raw"].to_numpy(dtype=np.int64)
        imu_ends = frame["end_timestamp_raw"].to_numpy(dtype=np.int64)
    if pressure_timestamps_raw is None:
        pressure_values = np.asarray(pressure_timestamps_s, dtype=float)
        pressure_starts = starts
        pressure_ends = ends
    else:
        pressure_values = np.asarray(pressure_timestamps_raw, dtype=np.int64)
        pressure_starts = frame["start_timestamp_raw"].to_numpy(dtype=np.int64)
        pressure_ends = frame["end_timestamp_raw"].to_numpy(dtype=np.int64)
    imu_start, imu_end, imu_count = _bounds(
        imu_values, imu_starts, imu_ends
    )
    pressure_start, pressure_end, pressure_count = _bounds(
        pressure_values, pressure_starts, pressure_ends
    )
    expected_imu = frame["imu_sample_count"].to_numpy(dtype=np.int64)
    expected_pressure = frame["pressure_sample_count"].to_numpy(dtype=np.int64)
    if not np.array_equal(imu_count, expected_imu):
        raise ValueError("Canonical IMU interval indices changed sample counts")
    if not np.array_equal(pressure_count, expected_pressure):
        raise ValueError(
            "Canonical pressure interval indices changed sample counts"
        )
    result = pd.DataFrame(
        {
            "dataset_id": frame["dataset_id"],
            "scenario_id": frame["scenario_id"],
            "building_id": frame["building_id"],
            "collection_run_id": frame["collection_run_id"],
            "device_id": frame["device_id"],
            "start_anchor_index": frame["start_dot_index"].astype(np.int32),
            "end_anchor_index": frame["end_dot_index"].astype(np.int32),
            "start_anchor_id": frame["start_anchor_id"],
            "end_anchor_id": frame["end_anchor_id"],
            "start_timestamp_s": starts,
            "end_timestamp_s": ends,
            "start_timestamp_raw": frame["start_timestamp_raw"].astype(
                np.int64
            ),
            "end_timestamp_raw": frame["end_timestamp_raw"].astype(np.int64),
            "delta_t_s": frame["delta_t_s"].astype(float),
            "start_z_m": frame["start_elevation_m"].astype(float),
            "end_z_m": frame["end_elevation_m"].astype(float),
            "delta_height_m": frame["delta_height_m"].astype(float),
            "is_adjacent": frame["is_adjacent"].astype(bool),
            "is_non_overlapping_eval_interval": frame[
                "is_non_overlapping_eval_interval"
            ].astype(bool),
            "is_all_valid_anchor_pair": frame[
                "all_valid_anchor_pairs"
            ].astype(bool),
            "interval_type": frame.apply(_interval_type, axis=1),
            "interval_family_membership": frame["interval_families"],
            "pressure_start_index": pressure_start,
            "pressure_end_index": pressure_end,
            "imu_start_index": imu_start,
            "imu_end_index": imu_end,
            "pressure_sample_count": pressure_count,
            "imu_sample_count": imu_count,
            "has_complete_pressure_coverage": frame[
                "has_complete_pressure_coverage"
            ].astype(bool),
            "has_complete_imu_coverage": frame[
                "has_complete_imu_coverage"
            ].astype(bool),
            "has_barometer": frame["has_barometer"].astype(bool),
            "core_fusion_eligible": frame["core_fusion_eligible"].astype(bool),
            "contains_pressure_anomaly": frame[
                "contains_pressure_anomaly"
            ].astype(bool),
            "pressure_anomaly_count": frame["pressure_anomaly_count"].astype(
                np.int32
            ),
            "validity_reason": frame["validity_reason"],
            "split_group_id": frame["split_group_id"],
            "interval_random_split_allowed": False,
            "independent_test_sample": False,
        }
    )
    forbidden = {
        "acc_x_mps2",
        "acc_y_mps2",
        "acc_z_mps2",
        "gyro_x_rps",
        "gyro_y_rps",
        "gyro_z_rps",
        "pressure_pa",
    }
    if forbidden & set(result.columns):
        raise AssertionError("Index-only interval table copied sensor values")
    return result
