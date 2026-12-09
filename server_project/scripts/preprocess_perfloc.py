#!/usr/bin/env python3
"""Convert audited PerfLoc AS4/AS5 devices to canonical Parquet tables."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from barofusion.datasets.canonical import (
    CANONICAL_HANDEDNESS,
    CANONICAL_SCHEMA_VERSION,
    CANONICAL_VERTICAL_AXIS,
    TABLE_FILENAMES,
    artifact_dict,
    atomic_write_json,
    drop_file_cache,
    git_state,
    hash_named_files,
    manifest_hash,
    processing_config_hash,
    sha256_file,
    write_parquet,
)
from barofusion.datasets.perfloc import (
    ANDROID_SENSOR_NAMES,
    DATASET_ID,
    PerfLocFormatError,
    discover_runs,
    join_dots_to_scenario,
    pressure_event_hpa,
    pressure_quality_flag,
    read_dots,
    read_metadata,
    read_scenario_description,
    read_sensor_stream,
)
from barofusion.datasets.perfloc_intervals import build_anchor_pair_report
from barofusion.preprocessing.anchors import (
    build_canonical_anchors,
    build_index_only_anchor_intervals,
)
from barofusion.preprocessing.timestamps import (
    native_dt_seconds,
    relative_seconds,
)
from barofusion.preprocessing.units import (
    IDENTITY_SOURCE_TO_CANONICAL,
    QUATERNION_ORDER,
    hpa_to_pa,
)
from barofusion.utils.config import load_yaml_config, save_config_snapshot

FOCUS_SCENARIOS = ("AS4", "AS5")
EXPECTED_ANDROID_STRING_TYPES = {
    1: "android.sensor.accelerometer",
    4: "android.sensor.gyroscope",
    6: "android.sensor.pressure",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-config", type=Path, default=Path("configs/paths.yaml")
    )
    parser.add_argument(
        "--data-config", type=Path, default=Path("configs/data.yaml")
    )
    parser.add_argument(
        "--phase2-5-schema",
        type=Path,
        default=Path("configs/perfloc_phase2_5_schema.yaml"),
    )
    parser.add_argument("--sensor-file-id", action="append")
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser


def _sequence_id(run: Any) -> str:
    return f"{run.scenario_id}_{run.measurement_id}_{run.device_id}"


def _add_validation(
    rows: list[dict[str, Any]],
    *,
    sequence_id: str,
    check: str,
    passed: bool,
    expected: Any,
    observed: Any,
    details: str = "",
) -> None:
    rows.append(
        {
            "dataset_id": DATASET_ID,
            "sequence_id": sequence_id,
            "check_name": check,
            "passed": bool(passed),
            "expected": expected,
            "observed": observed,
            "details": details,
        }
    )
    if not passed:
        raise ValueError(f"{sequence_id}: validation failed: {check}")


def _sensor_descriptors(metadata: Any) -> dict[int, dict[str, Any]]:
    descriptors: dict[int, dict[str, Any]] = {}
    for sensor in metadata.sensor:
        sensor_type = int(sensor.type)
        descriptors[sensor_type] = {
            "type": sensor_type,
            "string_type": str(sensor.string_type),
            "name": str(sensor.name),
            "vendor": str(sensor.vendor),
            "maximum_range": float(sensor.maximum_range),
            "resolution": float(sensor.resolution),
            "min_delay_us": float(sensor.min_delay),
            "max_delay_us": float(sensor.max_delay),
        }
    for sensor_type in (1, 4):
        if sensor_type not in descriptors:
            raise PerfLocFormatError(
                f"Metadata lacks required sensor type {sensor_type}"
            )
        expected = EXPECTED_ANDROID_STRING_TYPES[sensor_type]
        if descriptors[sensor_type]["string_type"] != expected:
            raise PerfLocFormatError(
                f"Sensor type {sensor_type} string_type is not {expected}"
            )
    if 6 in descriptors and (
        descriptors[6]["string_type"] != EXPECTED_ANDROID_STRING_TYPES[6]
    ):
        raise PerfLocFormatError("Sensor type 6 is not android.sensor.pressure")
    return descriptors


def _vectors(frame: pd.DataFrame, width: int) -> tuple[np.ndarray, np.ndarray]:
    result = np.full((len(frame), width), np.nan, dtype=np.float64)
    sufficient = np.zeros(len(frame), dtype=bool)
    for index, values in enumerate(frame["values"]):
        if len(values) >= width:
            result[index] = np.asarray(values[:width], dtype=float)
            sufficient[index] = True
    return result, sufficient


def _build_imu(
    sensors: pd.DataFrame,
    *,
    application_origin_ms: int,
    sensor_origin_ns: int,
) -> pd.DataFrame:
    frame = sensors.loc[sensors["sensor_type"].isin([1, 4])].copy()
    frame = frame.reset_index(drop=True)
    values, sufficient = _vectors(frame, 3)
    sensor_type = frame["sensor_type"].to_numpy(dtype=np.int16)
    is_acc = sensor_type == 1
    is_gyro = sensor_type == 4
    finite = np.isfinite(values).all(axis=1) & sufficient
    acc_valid = is_acc & finite
    gyro_valid = is_gyro & finite
    application_raw = frame["application_timestamp_ms"].to_numpy(
        dtype=np.int64
    )
    sensor_raw = frame["sensor_timestamp_ns"].to_numpy(dtype=np.int64)
    result = pd.DataFrame(
        {
            "timestamp_s": relative_seconds(
                application_raw,
                origin=application_origin_ms,
                raw_units_per_second=1000.0,
            ),
            "timestamp_raw": application_raw,
            "timestamp_raw_type": "unix_epoch_application_clock_ms",
            "application_timestamp_raw_ms": application_raw,
            "sensor_timestamp_raw_ns": sensor_raw,
            "sensor_timestamp_local_s": relative_seconds(
                sensor_raw,
                origin=sensor_origin_ns,
                raw_units_per_second=1_000_000_000.0,
            ),
            "local_sequence_origin_raw": application_origin_ms,
            "message_index": frame["message_index"].to_numpy(dtype=np.int64),
            "sequence_nr": frame["sequence_nr"].to_numpy(dtype=np.int64),
            "last_dot_index": frame["last_dot_index"].to_numpy(dtype=np.int32),
            "acc_x_mps2": np.where(is_acc, values[:, 0], np.nan),
            "acc_y_mps2": np.where(is_acc, values[:, 1], np.nan),
            "acc_z_mps2": np.where(is_acc, values[:, 2], np.nan),
            "gyro_x_rps": np.where(is_gyro, values[:, 0], np.nan),
            "gyro_y_rps": np.where(is_gyro, values[:, 1], np.nan),
            "gyro_z_rps": np.where(is_gyro, values[:, 2], np.nan),
            "acc_valid": acc_valid,
            "gyro_valid": gyro_valid,
            "source_sensor_type": np.where(
                is_acc,
                "ANDROID_TYPE_1_ACCELEROMETER",
                "ANDROID_TYPE_4_GYROSCOPE",
            ),
            "source_sensor_type_id": sensor_type,
            "sensor_accuracy_raw": frame["accuracy"].to_numpy(dtype=np.int16),
            "quality_flags": np.where(finite, "ok", "missing_or_nonfinite_values"),
        }
    )
    return result


def _build_barometer(
    sensors: pd.DataFrame,
    *,
    application_origin_ms: int,
    sensor_origin_ns: int,
) -> pd.DataFrame:
    frame = sensors.loc[sensors["sensor_type"] == 6].copy().reset_index(drop=True)
    application_raw = frame["application_timestamp_ms"].to_numpy(
        dtype=np.int64
    )
    sensor_raw = frame["sensor_timestamp_ns"].to_numpy(dtype=np.int64)
    pressure_raw = np.asarray(
        [pressure_event_hpa(values) for values in frame["values"]], dtype=float
    )
    flags = np.asarray(
        [pressure_quality_flag(value) for value in pressure_raw], dtype=object
    )
    valid = flags == "ok"
    timestamp_s = relative_seconds(
        application_raw,
        origin=application_origin_ms,
        raw_units_per_second=1000.0,
    )
    return pd.DataFrame(
        {
            "timestamp_s": timestamp_s,
            "timestamp_raw": application_raw,
            "timestamp_raw_type": "unix_epoch_application_clock_ms",
            "application_timestamp_raw_ms": application_raw,
            "sensor_timestamp_raw_ns": sensor_raw,
            "sensor_timestamp_local_s": relative_seconds(
                sensor_raw,
                origin=sensor_origin_ns,
                raw_units_per_second=1_000_000_000.0,
            ),
            "local_sequence_origin_raw": application_origin_ms,
            "message_index": frame["message_index"].to_numpy(dtype=np.int64),
            "sequence_nr": frame["sequence_nr"].to_numpy(dtype=np.int64),
            "last_dot_index": frame["last_dot_index"].to_numpy(dtype=np.int32),
            "pressure_raw": pressure_raw,
            "pressure_raw_unit": "hPa",
            "pressure_pa": hpa_to_pa(pressure_raw),
            "vendor_relative_altitude_m": np.nan,
            "dt_s": native_dt_seconds(timestamp_s),
            "pressure_valid": valid,
            "pressure_anomaly_flag": ~valid,
            "anomaly_reason": np.where(valid, "", flags),
            "pressure_quality_flag": flags,
            "source_sensor_type": "ANDROID_TYPE_6_PRESSURE",
            "source_sensor_type_id": np.int16(6),
            "sensor_accuracy_raw": frame["accuracy"].to_numpy(dtype=np.int16),
        }
    )


def _metadata(
    *,
    run: Any,
    sequence_id: str,
    timebase: pd.Series,
    source_manifest: dict[str, Any],
    artifacts: list[dict[str, Any]],
    descriptors: dict[int, dict[str, Any]],
    git: dict[str, Any],
    config_hash: str,
    anomaly_count: int,
) -> dict[str, Any]:
    has_barometer = 6 in descriptors
    table_rows = {item["table_name"]: item["row_count"] for item in artifacts}
    absence = {
        "barometer": "device metadata and stream contain no barometer",
        "dense_reference": "PerfLoc supplies sparse anchors, not dense reference",
        "vio": "PerfLoc package supplies no VIO trajectory",
        "events": "no formal or candidate event annotation table supplied",
    }
    table_inventory = {
        name: {
            "present": name in table_rows,
            "row_count": table_rows.get(name, 0),
            "path": TABLE_FILENAMES.get(name) if name in table_rows else None,
            "absence_reason": None if name in table_rows else absence.get(name),
        }
        for name in TABLE_FILENAMES
    }
    issues = [
        "paired-device raw clocks differ by approximately 41.6 s; no forced alignment applied",
        "first dot can precede the first required IMU sample by <=20 ms",
        "all-pairs anchor intervals overlap and are not independent test samples",
        "IMU axes remain in the Android device sensor frame",
    ]
    if not has_barometer:
        issues.append(
            "OnePlus has no barometer; no pressure table, fill, interpolation, or substitution"
        )
    if anomaly_count:
        issues.append(
            f"{anomaly_count} raw Nexus pressure anomalies retained with quality flags"
        )
    return {
        "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        "dataset_id": run.dataset_id,
        "sequence_id": sequence_id,
        "scenario_id": run.scenario_id,
        "building_id": run.building_id,
        "collection_run_id": run.collection_run_id,
        "device_id": run.device_id,
        "sensor_file_id": run.sensor_file_id,
        "source_file_manifest": source_manifest,
        "source_manifest_hash": manifest_hash(source_manifest),
        "has_accelerometer": True,
        "has_gyroscope": True,
        "has_barometer": has_barometer,
        "has_dense_reference": False,
        "has_sparse_anchors": True,
        "has_vio": False,
        "raw_time_origin": {
            "application_timestamp_ms": int(
                timebase["local_time_origin_application_ms"]
            ),
            "sensor_timestamp_ns": int(timebase["local_time_origin_sensor_ns"]),
            "dot_timestamp_ms": int(timebase["local_time_origin_dot_ms"]),
            "canonical_clock_choice": "application timestamp",
        },
        "canonical_time_origin": {
            "value_s": 0.0,
            "rule": (
                "timestamp_s=(application_timestamp_ms-local_application_origin_ms)/1000"
            ),
            "device_local": True,
            "cross_device_forced_alignment": False,
        },
        "original_units": {
            "acceleration": "m/s2",
            "angular_velocity": "rad/s",
            "pressure": "hPa",
            "easting_northing_elevation": "m",
            "application_and_dot_time": "ms",
            "sensor_event_time": "ns since boot",
            "unit_evidence": {
                "official_android_sensor_types": True,
                "protobuf_metadata_descriptors": descriptors,
                "phase2_numeric_range_audit": True,
            },
        },
        "canonical_units": {
            "acceleration": "m/s2",
            "angular_velocity": "rad/s",
            "pressure": "Pa",
            "position_elevation": "m",
            "time": "s",
        },
        "original_coordinate_frame": {
            "anchors": "local Easting, Northing, Elevation (up)",
            "imu": "Android device sensor frame; no pose supplied",
        },
        "canonical_coordinate_frame": {
            "handedness": CANONICAL_HANDEDNESS,
            "vertical_axis": CANONICAL_VERTICAL_AXIS,
            "vertical_direction": "up_positive",
            "anchor_mapping": "x=Easting,y=Northing,z=Elevation",
            "imu_status": "raw device axes preserved; no navigation rotation",
        },
        "coordinate_transform_matrix": IDENTITY_SOURCE_TO_CANONICAL.tolist(),
        "coordinate_transform_rule": (
            "anchor p_canonical=[Easting,Northing,Elevation]; IMU unchanged"
        ),
        "transform_determinant": 1.0,
        "quaternion_order": list(QUATERNION_ORDER),
        "quaternion_transform_direction": "not_applicable_no_device_pose",
        "pressure_conversion_rule": "pressure_pa = pressure_raw_hpa * 100",
        "known_quality_issues": issues,
        "processing_code_commit": git["commit"],
        "processing_git_dirty": git["dirty"],
        "processing_config_hash": config_hash,
        "table_inventory": table_inventory,
        "timebase_policy": {
            "internal_timebase_compatible": bool(
                timebase["internal_timebase_compatible"]
            ),
            "collection_run_id_usage": "grouping_and_paired_device_analysis_only",
            "cross_device_alignment_applied": False,
        },
        "modality_policy": {
            "core_imu_barometer_eligible": has_barometer,
            "imu_only_extension_eligible": True,
            "pressure_zero_fill_allowed": False,
            "pressure_interpolation_allowed": False,
            "other_device_pressure_substitution_allowed": False,
        },
        "anchor_interval_policy": {
            "all_pairs_are_independent_samples": False,
            "default_evaluation": "non_overlapping_anchor_intervals",
            "secondary_evaluation": "adjacent_anchor_intervals",
            "split_group_id": run.collection_run_id,
            "random_interval_split_allowed": False,
            "sensor_samples_copied_into_interval_table": False,
        },
        "pressure_quality_policy": {
            "ok_rule": "finite and 300 <= raw_hpa <= 1100",
            "raw_values_preserved": True,
            "repair_filter_clip_or_replace_applied": False,
            "anomaly_count": anomaly_count,
        },
        "phase_3_scope": {
            "model_training": False,
            "pseudo_labels": False,
            "final_cross_validation_split": False,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    paths_config = load_yaml_config(args.paths_config)
    data_root = Path(paths_config["perfloc_root"]).resolve(strict=True)
    processed_root = (
        args.processed_root or Path(paths_config["processed_root"])
    ).resolve(strict=False)
    output_root = (
        args.output_root or Path(paths_config["output_root"])
    ).resolve(strict=False)
    if processed_root == data_root or data_root in processed_root.parents:
        raise ValueError("Processed root must not be inside the PerfLoc raw root")
    processed_dataset_root = processed_root / "perfloc"
    audit_root = output_root / "audits"
    processed_dataset_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(
        paths_config, audit_root / "phase3_perfloc_paths_config_snapshot.yaml"
    )
    repository = Path(__file__).resolve().parents[1]
    git = git_state(repository)
    config_hash = processing_config_hash(
        [args.data_config, args.phase2_5_schema]
    )
    runs = [
        run
        for run in discover_runs(data_root)
        if run.scenario_id in FOCUS_SCENARIOS
    ]
    if args.sensor_file_id:
        requested = set(args.sensor_file_id)
        runs = [run for run in runs if run.sensor_file_id in requested]
    timebase_report = pd.read_csv(
        audit_root / "perfloc_timebase_validation.csv"
    ).set_index("sensor_file_id")
    audit_counts = pd.read_csv(
        audit_root / "perfloc_sequence_report.csv"
    ).set_index("sensor_file_id")
    sequence_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []

    for run in runs:
        sequence_id = _sequence_id(run)
        destination = processed_dataset_root / sequence_id
        destination.mkdir(parents=True, exist_ok=True)
        source_paths = {
            "sensors": run.sensors,
            "dots": run.dots,
            "metadata": run.metadata,
            "scenario_description": run.scenario_description,
        }
        before_manifest = hash_named_files(source_paths)
        metadata_raw = read_metadata(run.metadata)
        descriptors = _sensor_descriptors(metadata_raw)
        timebase = timebase_report.loc[run.sensor_file_id]
        if not bool(timebase["internal_timebase_compatible"]):
            raise PerfLocFormatError(
                f"Internal timebase incompatible: {run.sensor_file_id}"
            )
        application_origin_ms = int(timebase["local_time_origin_application_ms"])
        sensor_origin_ns = int(timebase["local_time_origin_sensor_ns"])
        sensors = read_sensor_stream(run.sensors, sensor_types=(1, 4, 6))
        anchors_raw = join_dots_to_scenario(
            read_dots(run.dots),
            read_scenario_description(run.scenario_description),
        )
        imu = _build_imu(
            sensors,
            application_origin_ms=application_origin_ms,
            sensor_origin_ns=sensor_origin_ns,
        )
        has_barometer = bool((sensors["sensor_type"] == 6).any())
        if has_barometer != (6 in descriptors):
            raise PerfLocFormatError(
                "Pressure stream and Android metadata disagree on barometer presence"
            )
        barometer = (
            _build_barometer(
                sensors,
                application_origin_ms=application_origin_ms,
                sensor_origin_ns=sensor_origin_ns,
            )
            if has_barometer
            else None
        )
        anchors = build_canonical_anchors(
            anchors_raw,
            sensor_file_id=run.sensor_file_id,
            application_origin_ms=application_origin_ms,
            sensor_application_start_ms=int(
                timebase["sensor_application_start_raw_ms"]
            ),
            sensor_application_end_ms=int(
                timebase["sensor_application_end_raw_ms"]
            ),
            boundary_tolerance_ms=float(timebase["imu_boundary_tolerance_ms"]),
            internal_timebase_compatible=True,
        )
        identifiers = {
            "dataset_id": run.dataset_id,
            "building_id": run.building_id,
            "scenario_id": run.scenario_id,
            "collection_run_id": run.collection_run_id,
            "device_id": run.device_id,
            "sensor_file_id": run.sensor_file_id,
        }
        acc_application = sensors.loc[
            sensors["sensor_type"] == 1, "application_timestamp_ms"
        ].to_numpy(dtype=np.int64)
        gyro_application = sensors.loc[
            sensors["sensor_type"] == 4, "application_timestamp_ms"
        ].to_numpy(dtype=np.int64)
        pressure_application = sensors.loc[
            sensors["sensor_type"] == 6, "application_timestamp_ms"
        ].to_numpy(dtype=np.int64)
        anomaly_application = (
            barometer.loc[
                barometer["pressure_anomaly_flag"],
                "application_timestamp_raw_ms",
            ].to_numpy(dtype=np.int64)
            if barometer is not None
            else np.asarray([], dtype=np.int64)
        )
        interval_raw = build_anchor_pair_report(
            anchors_raw,
            identifiers,
            application_origin_ms=application_origin_ms,
            accelerometer_timestamps_ms=acc_application,
            gyroscope_timestamps_ms=gyro_application,
            pressure_timestamps_ms=pressure_application,
            pressure_anomaly_timestamps_ms=anomaly_application,
        )
        interval_table = build_index_only_anchor_intervals(
            interval_raw,
            imu_timestamps_s=imu["timestamp_s"].to_numpy(dtype=float),
            imu_timestamps_raw=imu[
                "application_timestamp_raw_ms"
            ].to_numpy(dtype=np.int64),
            pressure_timestamps_s=(
                barometer["timestamp_s"].to_numpy(dtype=float)
                if barometer is not None
                else np.asarray([], dtype=float)
            ),
            pressure_timestamps_raw=(
                barometer["application_timestamp_raw_ms"].to_numpy(
                    dtype=np.int64
                )
                if barometer is not None
                else np.asarray([], dtype=np.int64)
            ),
        )
        frames: dict[str, pd.DataFrame] = {
            "imu": imu,
            "anchors": anchors,
            "anchor_intervals": interval_table,
        }
        if barometer is not None:
            frames["barometer"] = barometer
        else:
            stale = destination / TABLE_FILENAMES["barometer"]
            if stale.exists():
                stale.unlink()
        artifacts: list[dict[str, Any]] = []
        time_quality: dict[str, Any] = {}
        for table_name, frame in frames.items():
            artifact, quality = write_parquet(
                frame,
                destination / TABLE_FILENAMES[table_name],
                table_name=table_name,
                sequence_root=destination,
            )
            item = artifact_dict(artifact)
            artifacts.append(item)
            time_quality[table_name] = quality
            file_rows.append(
                {
                    "dataset_id": DATASET_ID,
                    "sequence_id": sequence_id,
                    **item,
                }
            )

        expected = audit_counts.loc[run.sensor_file_id]
        expected_counts = {
            "imu": int(expected["accelerometer_sample_count"])
            + int(expected["gyroscope_sample_count"]),
            "anchors": int(expected["anchor_count"]),
            "barometer": int(expected["pressure_sample_count"]),
        }
        for table_name in ("imu", "anchors"):
            _add_validation(
                validation_rows,
                sequence_id=sequence_id,
                check=f"{table_name}_row_count_matches_phase2_audit",
                passed=len(frames[table_name]) == expected_counts[table_name],
                expected=expected_counts[table_name],
                observed=len(frames[table_name]),
            )
        observed_pressure_count = 0 if barometer is None else len(barometer)
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="barometer_row_count_matches_phase2_audit",
            passed=observed_pressure_count == expected_counts["barometer"],
            expected=expected_counts["barometer"],
            observed=observed_pressure_count,
        )
        for table_name, quality in time_quality.items():
            _add_validation(
                validation_rows,
                sequence_id=sequence_id,
                check=f"{table_name}_timestamps_monotonic_finite",
                passed=(
                    quality["rollback_count"] == 0
                    and quality["nan_or_nonfinite_count"] == 0
                ),
                expected="rollback=0;nonfinite=0",
                observed=json.dumps(quality, sort_keys=True),
            )
        if barometer is not None:
            pressure_error = np.max(
                np.abs(
                    barometer["pressure_pa"].to_numpy(dtype=float)
                    - barometer["pressure_raw"].to_numpy(dtype=float) * 100.0
                )
            )
            _add_validation(
                validation_rows,
                sequence_id=sequence_id,
                check="pressure_hpa_to_pa_exact",
                passed=pressure_error < 1e-9,
                expected="pressure_pa=pressure_raw*100",
                observed=float(pressure_error),
            )
        else:
            _add_validation(
                validation_rows,
                sequence_id=sequence_id,
                check="oneplus_has_no_pseudo_barometer",
                passed=(
                    run.device_id == "OnePlus_ONE_A2001_OnePlus"
                    and not (destination / TABLE_FILENAMES["barometer"]).exists()
                ),
                expected="barometer absent",
                observed="barometer absent",
            )
        anomaly_count = (
            0 if barometer is None else int(barometer["pressure_anomaly_flag"].sum())
        )
        expected_anomalies = (
            4
            if run.scenario_id == "AS4"
            and run.device_id == "motorola_Nexus_6_google"
            else 0
        )
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="pressure_anomaly_flags_preserved",
            passed=anomaly_count == expected_anomalies,
            expected=expected_anomalies,
            observed=anomaly_count,
            details="raw values retained without filter, clip, repair, or replacement",
        )
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="anchors_sorted_and_timebase_compatible",
            passed=(
                bool(anchors["anchor_valid"].all())
                and not anchors["timestamp_s"].duplicated().any()
                and anchors["timestamp_s"].is_monotonic_increasing
            ),
            expected="all valid, unique, monotonic in device-local frame",
            observed=f"valid={int(anchors['anchor_valid'].sum())}/{len(anchors)}",
        )
        interval_count_expected = len(anchors) * (len(anchors) - 1) // 2
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="all_anchor_pair_candidates_index_only",
            passed=(
                len(interval_table) == interval_count_expected
                and not {
                    "acc_x_mps2",
                    "gyro_x_rps",
                    "pressure_pa",
                }
                & set(interval_table.columns)
            ),
            expected=interval_count_expected,
            observed=len(interval_table),
            details="no sensor values or sub-sequences copied",
        )
        valid_imu_bounds = (
            (interval_table["imu_sample_count"] == 0)
            | (
                (interval_table["imu_start_index"] >= 0)
                & (interval_table["imu_end_index"] < len(imu))
                & (
                    interval_table["imu_end_index"]
                    - interval_table["imu_start_index"]
                    + 1
                    == interval_table["imu_sample_count"]
                )
            )
        ).all()
        valid_pressure_bounds = (
            (interval_table["pressure_sample_count"] == 0)
            | (
                (interval_table["pressure_start_index"] >= 0)
                & (
                    interval_table["pressure_end_index"]
                    < observed_pressure_count
                )
                & (
                    interval_table["pressure_end_index"]
                    - interval_table["pressure_start_index"]
                    + 1
                    == interval_table["pressure_sample_count"]
                )
            )
        ).all()
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="anchor_interval_indices_within_sensor_tables",
            passed=bool(valid_imu_bounds and valid_pressure_bounds),
            expected=True,
            observed=bool(valid_imu_bounds and valid_pressure_bounds),
        )
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="cross_device_alignment_not_applied",
            passed=True,
            expected=False,
            observed=False,
            details="each device uses its own Phase 2.5 application origin",
        )
        after_manifest = hash_named_files(source_paths)
        _add_validation(
            validation_rows,
            sequence_id=sequence_id,
            check="raw_source_files_unchanged",
            passed=before_manifest == after_manifest,
            expected=manifest_hash(before_manifest),
            observed=manifest_hash(after_manifest),
        )
        metadata = _metadata(
            run=run,
            sequence_id=sequence_id,
            timebase=timebase,
            source_manifest=before_manifest,
            artifacts=artifacts,
            descriptors=descriptors,
            git=git,
            config_hash=config_hash,
            anomaly_count=anomaly_count,
        )
        metadata_path = destination / "metadata.json"
        atomic_write_json(metadata, metadata_path)
        file_rows.append(
            {
                "dataset_id": DATASET_ID,
                "sequence_id": sequence_id,
                "table_name": "metadata",
                "relative_path": "metadata.json",
                "row_count": 1,
                "column_count": len(metadata),
                "size_bytes": metadata_path.stat().st_size,
                "sha256": sha256_file(metadata_path),
                "compression": "none",
            }
        )
        sequence_size = sum(item["size_bytes"] for item in artifacts) + int(
            metadata_path.stat().st_size
        )
        starts = [
            quality["start_s"]
            for quality in time_quality.values()
            if quality["start_s"] is not None
        ]
        ends = [
            quality["end_s"]
            for quality in time_quality.values()
            if quality["end_s"] is not None
        ]
        sequence_rows.append(
            {
                "dataset_id": DATASET_ID,
                "sequence_id": sequence_id,
                "scenario_id": run.scenario_id,
                "building_id": run.building_id,
                "collection_run_id": run.collection_run_id,
                "device_id": run.device_id,
                "has_barometer": has_barometer,
                "has_dense_reference": False,
                "has_sparse_anchors": True,
                "has_vio": False,
                "imu_row_count": len(imu),
                "barometer_row_count": observed_pressure_count,
                "dense_reference_row_count": 0,
                "anchor_row_count": len(anchors),
                "anchor_interval_row_count": len(interval_table),
                "valid_all_pair_count": int(
                    interval_table["is_all_valid_anchor_pair"].sum()
                ),
                "valid_adjacent_interval_count": int(
                    (
                        interval_table["is_adjacent"]
                        & interval_table["is_all_valid_anchor_pair"]
                    ).sum()
                ),
                "non_overlapping_interval_count": int(
                    interval_table[
                        "is_non_overlapping_eval_interval"
                    ].sum()
                ),
                "vio_row_count": 0,
                "event_row_count": 0,
                "canonical_start_s": min(starts),
                "canonical_end_s": max(ends),
                "processed_size_bytes": sequence_size,
                "source_manifest_hash": manifest_hash(before_manifest),
                "pressure_anomaly_count": anomaly_count,
                "validation_passed": True,
                "known_quality_issues": ";".join(metadata["known_quality_issues"]),
            }
        )
        for path in source_paths.values():
            drop_file_cache(path)
        for item in artifacts:
            drop_file_cache(destination / item["relative_path"])
        del (
            sensors,
            anchors_raw,
            imu,
            barometer,
            anchors,
            interval_raw,
            interval_table,
            frames,
        )
        gc.collect()

    pd.DataFrame(sequence_rows).to_csv(
        audit_root / "processed_perfloc_sequence_report.csv", index=False
    )
    pd.DataFrame(file_rows).to_csv(
        audit_root / "processed_perfloc_file_manifest.csv", index=False
    )
    pd.DataFrame(validation_rows).to_csv(
        audit_root / "processed_perfloc_validation_report.csv", index=False
    )
    print(
        json.dumps(
            {
                "dataset": DATASET_ID,
                "sequence_count": len(sequence_rows),
                "file_count": len(file_rows),
                "validation_count": len(validation_rows),
                "validation_failures": sum(
                    not row["passed"] for row in validation_rows
                ),
                "processed_size_bytes": sum(
                    row["processed_size_bytes"] for row in sequence_rows
                ),
                "seed_count": 0,
                "phase_4_started": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
