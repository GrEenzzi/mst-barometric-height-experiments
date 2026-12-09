"""Build native pressure-event and sparse-supervision index tables."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from barofusion.physics.barometric_height import hypsometric_delta_height
from barofusion.preprocessing.imu_intervals import (
    event_span_is_contiguous,
    locate_imu_interval,
)


def _maximum_native_gap(timestamp_s: np.ndarray) -> float:
    positive = np.diff(timestamp_s)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    return float(max(5.0, 5.0 * np.median(positive))) if len(positive) else 5.0


def build_baro_event_index(
    metadata: dict[str, Any],
    barometer: pd.DataFrame,
    imu: pd.DataFrame,
    *,
    sequence_relative_path: str,
    dense_reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create one row per real pressure sample and half-open IMU row indices."""

    barometer = barometer.reset_index(drop=True)
    timestamp = barometer["timestamp_s"].to_numpy(float)
    if len(timestamp) and np.any(np.diff(timestamp) < 0):
        raise ValueError("barometer timestamps must be monotonic")
    pressure = barometer["pressure_pa"].to_numpy(float)
    pressure_valid = barometer["pressure_valid"].fillna(False).to_numpy(bool)
    anomaly = (
        barometer["pressure_anomaly_flag"].fillna(False).to_numpy(bool)
    )
    maximum_gap_s = _maximum_native_gap(timestamp)
    local_reference_pressure = (
        float(pressure[np.flatnonzero(pressure_valid)[0]])
        if np.any(pressure_valid)
        else np.nan
    )
    reference_at_event = np.full(len(barometer), np.nan, dtype=float)
    if dense_reference is not None:
        reference = dense_reference.loc[
            dense_reference["position_valid"].fillna(False)
        ].dropna(subset=["timestamp_s", "z_m"])
        reference_time = reference["timestamp_s"].to_numpy(float)
        reference_z = reference["z_m"].to_numpy(float)
        inside = (
            (timestamp >= reference_time[0]) & (timestamp <= reference_time[-1])
            if len(reference_time)
            else np.zeros(len(timestamp), dtype=bool)
        )
        reference_at_event[inside] = np.interp(
            timestamp[inside], reference_time, reference_z
        )
    rows: list[dict[str, Any]] = []
    for event_index in range(len(barometer)):
        first = event_index == 0
        previous_residual = rows[-1]["residual_target_m"] if rows else np.nan
        adjacent_pair_valid = bool(np.isfinite(previous_residual))
        previous_index = event_index - 1
        previous_timestamp = np.nan if first else timestamp[previous_index]
        delta_t = np.nan if first else timestamp[event_index] - previous_timestamp
        interval = locate_imu_interval(
            imu, previous_timestamp, timestamp[event_index]
        )
        physical_valid = bool(
            not first
            and pressure_valid[previous_index]
            and pressure_valid[event_index]
            and np.isfinite(delta_t)
            and delta_t > 0
            and delta_t <= maximum_gap_s
        )
        physical = (
            float(
                hypsometric_delta_height(
                    pressure[previous_index], pressure[event_index]
                )
            )
            if physical_valid
            else np.nan
        )
        reference_delta = (
            float(reference_at_event[event_index] - reference_at_event[previous_index])
            if not first
            and np.isfinite(reference_at_event[event_index])
            and np.isfinite(reference_at_event[previous_index])
            else np.nan
        )
        residual = (
            reference_delta - physical
            if np.isfinite(reference_delta) and np.isfinite(physical)
            else np.nan
        )
        flags = []
        if first:
            flags.append("sequence_initial_pressure_reference")
        if not pressure_valid[event_index]:
            flags.append("invalid_pressure")
        if anomaly[event_index]:
            flags.append("pressure_anomaly_raw_retained")
        if not first and delta_t > maximum_gap_s:
            flags.append("pressure_time_discontinuity")
        if not first and not interval.complete:
            flags.append("incomplete_imu_interval")
        if metadata["dataset_id"] == "ADVIO" and not np.isfinite(reference_delta):
            flags.append("reference_delta_unavailable")
        if metadata["dataset_id"] != "ADVIO":
            flags.append("event_target_intentionally_unavailable")
        rows.append(
            {
                "dataset_id": metadata["dataset_id"],
                "sequence_id": metadata["sequence_id"],
                "scenario_id": metadata["scenario_id"],
                "building_id": metadata["building_id"],
                "collection_run_id": metadata["collection_run_id"],
                "device_id": metadata["device_id"],
                "sequence_relative_path": sequence_relative_path,
                "baro_event_index": event_index,
                "timestamp_s": timestamp[event_index],
                "timestamp_raw": barometer.at[event_index, "timestamp_raw"],
                "timestamp_raw_type": barometer.at[
                    event_index, "timestamp_raw_type"
                ],
                "previous_event_timestamp_s": previous_timestamp,
                "delta_t_s": delta_t,
                "pressure_index": event_index,
                "previous_pressure_index": (
                    pd.NA if first else previous_index
                ),
                "pressure_pa": pressure[event_index],
                "previous_pressure_pa": (
                    np.nan if first else pressure[previous_index]
                ),
                "local_reference_pressure_pa": local_reference_pressure,
                "relative_log_pressure": (
                    float(np.log(pressure[event_index] / local_reference_pressure))
                    if pressure_valid[event_index]
                    and np.isfinite(local_reference_pressure)
                    else np.nan
                ),
                "pressure_derivative_pa_s": (
                    (pressure[event_index] - pressure[previous_index]) / delta_t
                    if physical_valid
                    else np.nan
                ),
                "imu_start_index": (
                    pd.NA if first else interval.start_index
                ),
                "imu_end_index": (
                    pd.NA if first else interval.end_index
                ),
                "imu_sample_count": 0 if first else interval.sample_count,
                "has_complete_imu_interval": (
                    False if first else interval.complete
                ),
                "has_accelerometer_interval": (
                    False if first else interval.has_accelerometer
                ),
                "has_gyroscope_interval": (
                    False if first else interval.has_gyroscope
                ),
                "has_barometer": True,
                "pressure_valid": pressure_valid[event_index],
                "pressure_anomaly_flag": anomaly[event_index],
                "sequence_elapsed_time_s": timestamp[event_index],
                "maximum_allowed_gap_s": maximum_gap_s,
                "physical_delta_height_m": physical,
                "reference_height_at_event_m": reference_at_event[event_index],
                "reference_delta_height_m": reference_delta,
                "residual_target_m": residual,
                "target_available": np.isfinite(residual),
                "previous_residual_target_m": previous_residual,
                "residual_pair_previous_event_index": (
                    pd.NA if not adjacent_pair_valid else event_index - 1
                ),
                "adjacent_residual_pair_valid": bool(
                    adjacent_pair_valid and np.isfinite(residual)
                ),
                "residual_autocorrelation_analysis_eligible": bool(
                    adjacent_pair_valid and np.isfinite(residual)
                ),
                "event_training_valid": bool(
                    physical_valid
                    and interval.complete
                    and (
                        metadata["dataset_id"] != "ADVIO"
                        or np.isfinite(reference_delta)
                    )
                ),
                "source_quality_flags": ";".join(flags) if flags else "ok",
                "sequence_run_block_id": (
                    f"{metadata['dataset_id']}::{metadata['collection_run_id']}"
                ),
                "candidate_annotation_used": False,
                "physics_calibration_used": False,
            }
        )
    result = pd.DataFrame(rows)
    for column in [
        "previous_pressure_index",
        "residual_pair_previous_event_index",
        "imu_start_index",
        "imu_end_index",
    ]:
        result[column] = result[column].astype("Int64")
    return result


def _span_values(
    events: pd.DataFrame, start: int, end: int
) -> tuple[float, float, float, bool]:
    delta = events["delta_t_s"].to_numpy(float)
    maximum_gap = float(events["maximum_allowed_gap_s"].iloc[0])
    contiguous = event_span_is_contiguous(
        delta, start, end, maximum_gap_s=maximum_gap
    )
    span = events.iloc[start + 1 : end + 1]
    valid = bool(
        contiguous
        and span["event_training_valid"].all()
        and span["physical_delta_height_m"].notna().all()
        and span["reference_delta_height_m"].notna().all()
    )
    physical_sum = (
        float(span["physical_delta_height_m"].sum()) if valid else np.nan
    )
    reference_delta = (
        float(
            events.iloc[end]["reference_height_at_event_m"]
            - events.iloc[start]["reference_height_at_event_m"]
        )
        if valid
        else np.nan
    )
    residual_sum = (
        reference_delta - physical_sum if valid else np.nan
    )
    return physical_sum, reference_delta, residual_sum, valid


def build_advio_event_horizons(
    events: pd.DataFrame, horizons: Iterable[int] = (1, 2, 4, 8)
) -> pd.DataFrame:
    """Construct native event-count horizons within one ADVIO sequence."""

    if events["dataset_id"].nunique() != 1 or events["dataset_id"].iloc[0] != "ADVIO":
        raise ValueError("ADVIO event horizons require one ADVIO sequence")
    rows = []
    for horizon in horizons:
        if horizon <= 0:
            raise ValueError("event-count horizon must be positive")
        for start in range(0, len(events) - horizon):
            end = start + int(horizon)
            physical, reference, residual, valid = _span_values(
                events, start, end
            )
            rows.append(
                {
                    "dataset_id": "ADVIO",
                    "sequence_id": events["sequence_id"].iloc[0],
                    "collection_run_id": events["collection_run_id"].iloc[0],
                    "device_id": events["device_id"].iloc[0],
                    "sequence_relative_path": events[
                        "sequence_relative_path"
                    ].iloc[0],
                    "start_event_index": start,
                    "end_event_index": end,
                    "event_count": int(horizon),
                    "actual_delta_t_s": float(
                        events.iloc[end]["timestamp_s"]
                        - events.iloc[start]["timestamp_s"]
                    ),
                    "physical_height_sum_m": physical,
                    "reference_height_delta_m": reference,
                    "residual_sum_target_m": residual,
                    "valid": valid,
                    "sequence_run_block_id": events[
                        "sequence_run_block_id"
                    ].iloc[0],
                    "candidate_annotation_used": False,
                }
            )
    return pd.DataFrame(rows)


def build_advio_time_horizons(
    events: pd.DataFrame,
    durations_s: Iterable[float] = (2.0, 4.0, 8.0, 16.0),
) -> pd.DataFrame:
    """Construct first-at-or-after native time horizons within one sequence."""

    timestamp = events["timestamp_s"].to_numpy(float)
    rows = []
    for requested in durations_s:
        if requested <= 0:
            raise ValueError("requested duration must be positive")
        for start in range(len(events)):
            end = int(
                np.searchsorted(timestamp, timestamp[start] + requested, side="left")
            )
            if end >= len(events):
                continue
            physical, reference, residual, valid = _span_values(
                events, start, end
            )
            actual = float(timestamp[end] - timestamp[start])
            rows.append(
                {
                    "dataset_id": "ADVIO",
                    "sequence_id": events["sequence_id"].iloc[0],
                    "collection_run_id": events["collection_run_id"].iloc[0],
                    "device_id": events["device_id"].iloc[0],
                    "sequence_relative_path": events[
                        "sequence_relative_path"
                    ].iloc[0],
                    "requested_duration_s": float(requested),
                    "actual_duration_s": actual,
                    "start_event_index": start,
                    "end_event_index": end,
                    "event_count": end - start,
                    "time_matching_error_s": actual - float(requested),
                    "physical_height_sum_m": physical,
                    "reference_height_delta_m": reference,
                    "residual_sum_target_m": residual,
                    "valid": valid,
                    "sequence_run_block_id": events[
                        "sequence_run_block_id"
                    ].iloc[0],
                    "candidate_annotation_used": False,
                }
            )
    return pd.DataFrame(rows)


def _nullable_index(value: Any) -> Any:
    return pd.NA if pd.isna(value) else int(value)


def _build_perfloc_anchor_supervision_reference(
    metadata: dict[str, Any],
    anchors: pd.DataFrame,
    source_intervals: pd.DataFrame,
    barometer: pd.DataFrame | None,
    *,
    sequence_relative_path: str,
) -> pd.DataFrame:
    """Expand three interval memberships into index-only sparse supervision rows."""

    has_barometer = bool(metadata["has_barometer"]) and barometer is not None
    families = [
        ("adjacent_anchor_interval", "is_adjacent"),
        ("non_overlapping_eval_interval", "is_non_overlapping_eval_interval"),
        ("all_valid_anchor_pair", "is_all_valid_anchor_pair"),
    ]
    rows: list[dict[str, Any]] = []
    for interval_type, selector in families:
        selected = source_intervals.loc[
            source_intervals[selector].fillna(False)
        ]
        for source_index, interval in selected.iterrows():
            pressure_start = _nullable_index(interval["pressure_start_index"])
            pressure_end = _nullable_index(interval["pressure_end_index"])
            physical = np.nan
            if (
                has_barometer
                and pressure_start is not pd.NA
                and pressure_end is not pd.NA
                and 0 <= pressure_start <= pressure_end < len(barometer)
            ):
                physical = float(
                    hypsometric_delta_height(
                        barometer.iloc[pressure_start]["pressure_pa"],
                        barometer.iloc[pressure_end]["pressure_pa"],
                    )
                )
            delta_height = float(interval["delta_height_m"])
            residual = (
                delta_height - physical if np.isfinite(physical) else np.nan
            )
            valid_anchor_pair = bool(
                str(interval["validity_reason"]).startswith("valid_")
                and abs(delta_height) > 0
                and interval["has_complete_imu_coverage"]
            )
            core_valid = bool(
                valid_anchor_pair
                and has_barometer
                and interval["has_complete_pressure_coverage"]
                and interval["core_fusion_eligible"]
            )
            source_flags = []
            if not has_barometer:
                source_flags.append("missing_barometer_metadata_only")
            if interval["contains_pressure_anomaly"]:
                source_flags.append("pressure_anomaly_raw_retained")
            if interval_type == "all_valid_anchor_pair":
                source_flags.append("correlated_all_pairs_descriptive_only")
            if not core_valid:
                source_flags.append(str(interval["validity_reason"]))
            rows.append(
                {
                    "dataset_id": metadata["dataset_id"],
                    "sequence_id": metadata["sequence_id"],
                    "scenario_id": metadata["scenario_id"],
                    "building_id": metadata["building_id"],
                    "collection_run_id": metadata["collection_run_id"],
                    "device_id": metadata["device_id"],
                    "sequence_relative_path": sequence_relative_path,
                    "source_interval_row_index": int(source_index),
                    "start_anchor_index": int(interval["start_anchor_index"]),
                    "end_anchor_index": int(interval["end_anchor_index"]),
                    "start_anchor_id": interval["start_anchor_id"],
                    "end_anchor_id": interval["end_anchor_id"],
                    "start_timestamp_s": float(interval["start_timestamp_s"]),
                    "end_timestamp_s": float(interval["end_timestamp_s"]),
                    "start_barometer_event_index": pressure_start,
                    "end_barometer_event_index": pressure_end,
                    "start_imu_index": _nullable_index(
                        interval["imu_start_index"]
                    ),
                    "end_imu_index": (
                        pd.NA
                        if pd.isna(interval["imu_end_index"])
                        else int(interval["imu_end_index"]) + 1
                    ),
                    "delta_t_s": float(interval["delta_t_s"]),
                    "delta_height_m": delta_height,
                    "physical_height_sum_m": physical,
                    "residual_sum_target_m": residual,
                    "pressure_sample_count": int(
                        interval["pressure_sample_count"]
                    ),
                    "imu_sample_count": int(interval["imu_sample_count"]),
                    "anomaly_flag": bool(
                        interval["contains_pressure_anomaly"]
                    ),
                    "pressure_anomaly_count": int(
                        interval["pressure_anomaly_count"]
                    ),
                    "has_barometer": has_barometer,
                    "has_complete_pressure_coverage": bool(
                        interval["has_complete_pressure_coverage"]
                    ),
                    "has_complete_imu_coverage": bool(
                        interval["has_complete_imu_coverage"]
                    ),
                    "interval_type": interval_type,
                    "is_independent_eval_unit": bool(
                        interval_type == "non_overlapping_eval_interval"
                        and valid_anchor_pair
                    ),
                    "eligible_for_sparse_training": bool(
                        interval_type == "adjacent_anchor_interval"
                        and core_valid
                    ),
                    "eligible_for_core_dataloader": bool(
                        core_valid
                        and interval_type != "all_valid_anchor_pair"
                    ),
                    "sample_weight": 0.0,
                    "validity_reason": str(interval["validity_reason"]),
                    "source_quality_flags": (
                        ";".join(source_flags) if source_flags else "ok"
                    ),
                    "sequence_run_block_id": (
                        f"PerfLoc::{metadata['collection_run_id']}"
                    ),
                    "sensor_subsequence_copied": False,
                    "independent_route_generalization": False,
                }
            )
    result = pd.DataFrame(rows)
    for column in [
        "start_barometer_event_index",
        "end_barometer_event_index",
        "start_imu_index",
        "end_imu_index",
    ]:
        result[column] = result[column].astype("Int64")
    eligible = result["eligible_for_sparse_training"]
    if eligible.any():
        counts = result.loc[eligible].groupby(
            ["scenario_id", "collection_run_id", "device_id"]
        )["sequence_id"].transform("size")
        weight = 1.0 / counts.to_numpy(float)
        weight *= len(weight) / weight.sum()
        result.loc[eligible, "sample_weight"] = weight
    return result



def build_perfloc_anchor_supervision(
    metadata: dict[str, Any],
    anchors: pd.DataFrame,
    source_intervals: pd.DataFrame,
    barometer: pd.DataFrame | None,
    *,
    sequence_relative_path: str,
) -> pd.DataFrame:
    """Vectorized expansion of three index-only supervision families."""

    del anchors
    has_barometer = bool(metadata["has_barometer"]) and barometer is not None
    output = []
    for interval_type, selector in (
        ("adjacent_anchor_interval", "is_adjacent"),
        ("non_overlapping_eval_interval", "is_non_overlapping_eval_interval"),
        ("all_valid_anchor_pair", "is_all_valid_anchor_pair"),
    ):
        source = source_intervals.loc[
            source_intervals[selector].fillna(False)
        ].copy()
        count = len(source)
        pressure_start = pd.to_numeric(
            source["pressure_start_index"], errors="coerce"
        ).astype("Int64")
        pressure_end = pd.to_numeric(
            source["pressure_end_index"], errors="coerce"
        ).astype("Int64")
        physical = np.full(count, np.nan)
        pressure_index_valid = (
            pressure_start.notna()
            & pressure_end.notna()
            & (pressure_start >= 0)
            & (pressure_end >= pressure_start)
        )
        if has_barometer:
            pressure_index_valid &= pressure_end < len(barometer)
            positions = np.flatnonzero(pressure_index_valid.to_numpy())
            starts = pressure_start.iloc[positions].to_numpy(int)
            ends = pressure_end.iloc[positions].to_numpy(int)
            pressure_values = barometer["pressure_pa"].to_numpy(float)
            physical[positions] = hypsometric_delta_height(
                pressure_values[starts], pressure_values[ends]
            )
        delta_height = source["delta_height_m"].to_numpy(float)
        valid_anchor_pair = (
            source["validity_reason"].astype(str).str.startswith("valid_").to_numpy()
            & (np.abs(delta_height) > 0)
            & source["has_complete_imu_coverage"].fillna(False).to_numpy(bool)
        )
        core_valid = (
            valid_anchor_pair
            & has_barometer
            & source["has_complete_pressure_coverage"].fillna(False).to_numpy(bool)
            & source["core_fusion_eligible"].fillna(False).to_numpy(bool)
        )
        residual = delta_height - physical
        flags = np.full(count, "", dtype=object)

        def add_flag(mask: np.ndarray, text: str) -> None:
            current = flags[mask]
            flags[mask] = np.where(current == "", text, current + ";" + text)

        if not has_barometer:
            add_flag(np.ones(count, dtype=bool), "missing_barometer_metadata_only")
        add_flag(
            source["contains_pressure_anomaly"].fillna(False).to_numpy(bool),
            "pressure_anomaly_raw_retained",
        )
        if interval_type == "all_valid_anchor_pair":
            add_flag(
                np.ones(count, dtype=bool),
                "correlated_all_pairs_descriptive_only",
            )
        add_flag(~core_valid, "not_core_imu_barometer_eligible")
        flags[flags == ""] = "ok"
        frame = pd.DataFrame(
            {
                "dataset_id": metadata["dataset_id"],
                "sequence_id": metadata["sequence_id"],
                "scenario_id": metadata["scenario_id"],
                "building_id": metadata["building_id"],
                "collection_run_id": metadata["collection_run_id"],
                "device_id": metadata["device_id"],
                "sequence_relative_path": sequence_relative_path,
                "source_interval_row_index": source.index.to_numpy(int),
                "start_anchor_index": source["start_anchor_index"].to_numpy(int),
                "end_anchor_index": source["end_anchor_index"].to_numpy(int),
                "start_anchor_id": source["start_anchor_id"].to_numpy(),
                "end_anchor_id": source["end_anchor_id"].to_numpy(),
                "start_timestamp_s": source["start_timestamp_s"].to_numpy(float),
                "end_timestamp_s": source["end_timestamp_s"].to_numpy(float),
                "start_barometer_event_index": pressure_start,
                "end_barometer_event_index": pressure_end,
                "start_imu_index": pd.to_numeric(
                    source["imu_start_index"], errors="coerce"
                ).astype("Int64"),
                "end_imu_index": (
                    pd.to_numeric(source["imu_end_index"], errors="coerce") + 1
                ).astype("Int64"),
                "delta_t_s": source["delta_t_s"].to_numpy(float),
                "delta_height_m": delta_height,
                "physical_height_sum_m": physical,
                "residual_sum_target_m": residual,
                "pressure_sample_count": source[
                    "pressure_sample_count"
                ].to_numpy(int),
                "imu_sample_count": source["imu_sample_count"].to_numpy(int),
                "anomaly_flag": source[
                    "contains_pressure_anomaly"
                ].fillna(False).to_numpy(bool),
                "pressure_anomaly_count": source[
                    "pressure_anomaly_count"
                ].fillna(0).to_numpy(int),
                "has_barometer": has_barometer,
                "has_complete_pressure_coverage": source[
                    "has_complete_pressure_coverage"
                ].fillna(False).to_numpy(bool),
                "has_complete_imu_coverage": source[
                    "has_complete_imu_coverage"
                ].fillna(False).to_numpy(bool),
                "interval_type": interval_type,
                "is_independent_eval_unit": (
                    interval_type == "non_overlapping_eval_interval"
                )
                & valid_anchor_pair,
                "eligible_for_sparse_training": (
                    interval_type == "adjacent_anchor_interval"
                )
                & core_valid,
                "eligible_for_core_dataloader": core_valid
                & (interval_type != "all_valid_anchor_pair"),
                "sample_weight": 0.0,
                "validity_reason": source["validity_reason"].astype(str).to_numpy(),
                "source_quality_flags": flags,
                "sequence_run_block_id": (
                    f"PerfLoc::{metadata['collection_run_id']}"
                ),
                "sensor_subsequence_copied": False,
                "independent_route_generalization": False,
            }
        )
        output.append(frame)
    result = pd.concat(output, ignore_index=True)
    for column in (
        "start_barometer_event_index",
        "end_barometer_event_index",
        "start_imu_index",
        "end_imu_index",
    ):
        result[column] = result[column].astype("Int64")
    return result
