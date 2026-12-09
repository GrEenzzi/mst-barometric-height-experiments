#!/usr/bin/env python3
"""Convert all audited ADVIO sequences to canonical, lossless Parquet tables."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from barofusion.datasets.advio import (
    discover_sequence_ids,
    load_sequence,
    read_manual_annotations,
)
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
from barofusion.preprocessing.timestamps import (
    native_dt_seconds,
    relative_seconds,
    stable_time_order,
)
from barofusion.preprocessing.units import (
    ADVIO_Y_UP_TO_CANONICAL_Z_UP,
    QUATERNION_ORDER,
    advio_arkit_tracking_validity,
    advio_acceleration_mps2,
    kpa_to_pa,
    preserve_wxyz_quaternions,
    quaternion_validity,
    transform_positions,
)
from barofusion.utils.config import load_yaml_config, save_config_snapshot

DATASET_ID = "ADVIO"
DEVICE_ID = "Apple_iPhone_6S"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-config", type=Path, default=Path("configs/paths.yaml")
    )
    parser.add_argument(
        "--data-config", type=Path, default=Path("configs/data.yaml")
    )
    parser.add_argument("--sequence-id", type=int, action="append")
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser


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


def _build_imu(
    accelerometer: pd.DataFrame,
    gyroscope: pd.DataFrame,
    *,
    origin_s: float,
) -> pd.DataFrame:
    acc_raw = accelerometer["timestamp_s"].to_numpy(dtype=float)
    gyro_raw = gyroscope["timestamp_s"].to_numpy(dtype=float)
    acc_values = advio_acceleration_mps2(
        accelerometer[["acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2"]]
    )
    gyro_values = gyroscope[
        ["gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s"]
    ].to_numpy(dtype=float)
    acc_valid = np.isfinite(acc_values).all(axis=1) & np.isfinite(acc_raw)
    gyro_valid = np.isfinite(gyro_values).all(axis=1) & np.isfinite(gyro_raw)
    acc = pd.DataFrame(
        {
            "timestamp_s": relative_seconds(
                acc_raw, origin=origin_s, raw_units_per_second=1.0
            ),
            "timestamp_raw": acc_raw,
            "timestamp_raw_type": "advio_sequence_clock_seconds",
            "application_timestamp_raw_ms": pd.array(
                [pd.NA] * len(acc_raw), dtype="Int64"
            ),
            "sensor_timestamp_raw_ns": pd.array(
                [pd.NA] * len(acc_raw), dtype="Int64"
            ),
            "local_sequence_origin_raw": origin_s,
            "acc_x_mps2": acc_values[:, 0],
            "acc_y_mps2": acc_values[:, 1],
            "acc_z_mps2": acc_values[:, 2],
            "gyro_x_rps": np.nan,
            "gyro_y_rps": np.nan,
            "gyro_z_rps": np.nan,
            "acc_valid": acc_valid,
            "gyro_valid": False,
            "source_sensor_type": "ADVIO_ACCELEROMETER",
            "source_sensor_type_id": pd.array(
                [pd.NA] * len(acc_raw), dtype="Int16"
            ),
            "source_row_index": np.arange(len(acc_raw), dtype=np.int64),
            "quality_flags": np.where(acc_valid, "ok", "nonfinite_measurement"),
        }
    )
    gyro = pd.DataFrame(
        {
            "timestamp_s": relative_seconds(
                gyro_raw, origin=origin_s, raw_units_per_second=1.0
            ),
            "timestamp_raw": gyro_raw,
            "timestamp_raw_type": "advio_sequence_clock_seconds",
            "application_timestamp_raw_ms": pd.array(
                [pd.NA] * len(gyro_raw), dtype="Int64"
            ),
            "sensor_timestamp_raw_ns": pd.array(
                [pd.NA] * len(gyro_raw), dtype="Int64"
            ),
            "local_sequence_origin_raw": origin_s,
            "acc_x_mps2": np.nan,
            "acc_y_mps2": np.nan,
            "acc_z_mps2": np.nan,
            "gyro_x_rps": gyro_values[:, 0],
            "gyro_y_rps": gyro_values[:, 1],
            "gyro_z_rps": gyro_values[:, 2],
            "acc_valid": False,
            "gyro_valid": gyro_valid,
            "source_sensor_type": "ADVIO_GYROSCOPE",
            "source_sensor_type_id": pd.array(
                [pd.NA] * len(gyro_raw), dtype="Int16"
            ),
            "source_row_index": np.arange(len(gyro_raw), dtype=np.int64),
            "quality_flags": np.where(
                gyro_valid, "ok", "nonfinite_measurement"
            ),
        }
    )
    result = pd.concat([acc, gyro], ignore_index=True)
    result = result.iloc[stable_time_order(result["timestamp_s"])].reset_index(
        drop=True
    )
    return result


def _build_barometer(frame: pd.DataFrame, *, origin_s: float) -> pd.DataFrame:
    raw_time = frame["timestamp_s"].to_numpy(dtype=float)
    raw_pressure = frame["pressure_kpa"].to_numpy(dtype=float)
    pressure_pa = kpa_to_pa(raw_pressure)
    valid = np.isfinite(raw_pressure) & np.isfinite(pressure_pa) & (pressure_pa > 0)
    return pd.DataFrame(
        {
            "timestamp_s": relative_seconds(
                raw_time, origin=origin_s, raw_units_per_second=1.0
            ),
            "timestamp_raw": raw_time,
            "timestamp_raw_type": "advio_sequence_clock_seconds",
            "application_timestamp_raw_ms": pd.array(
                [pd.NA] * len(frame), dtype="Int64"
            ),
            "sensor_timestamp_raw_ns": pd.array(
                [pd.NA] * len(frame), dtype="Int64"
            ),
            "local_sequence_origin_raw": origin_s,
            "pressure_raw": raw_pressure,
            "pressure_raw_unit": "kPa",
            "pressure_pa": pressure_pa,
            "vendor_relative_altitude_m": frame[
                "vendor_relative_altitude_m"
            ].to_numpy(dtype=float),
            "dt_s": native_dt_seconds(
                relative_seconds(
                    raw_time, origin=origin_s, raw_units_per_second=1.0
                )
            ),
            "pressure_valid": valid,
            "pressure_anomaly_flag": ~valid,
            "anomaly_reason": np.where(valid, "", "invalid_nonfinite_or_nonpositive"),
            "source_sensor_type": "ADVIO_COREMOTION_BAROMETER",
            "source_sensor_type_id": pd.array(
                [pd.NA] * len(frame), dtype="Int16"
            ),
        }
    )


def _build_pose(
    frame: pd.DataFrame,
    *,
    origin_s: float,
    table_name: str,
    sequence_number: int,
) -> pd.DataFrame:
    raw_time = frame["timestamp_s"].to_numpy(dtype=float)
    raw_position = frame[
        ["position_x_m", "position_y_m", "position_z_m"]
    ].to_numpy(dtype=float)
    canonical = transform_positions(
        raw_position, ADVIO_Y_UP_TO_CANONICAL_Z_UP
    )
    raw_quaternion = frame[
        ["quaternion_w", "quaternion_x", "quaternion_y", "quaternion_z"]
    ].to_numpy(dtype=float)
    quaternions = preserve_wxyz_quaternions(raw_quaternion)
    position_valid = np.isfinite(canonical).all(axis=1)
    orientation_valid = quaternion_validity(quaternions)
    common = {
        "timestamp_s": relative_seconds(
            raw_time, origin=origin_s, raw_units_per_second=1.0
        ),
        "timestamp_raw": raw_time,
        "timestamp_raw_type": "advio_sequence_clock_seconds",
        "local_sequence_origin_raw": origin_s,
        "x_m": canonical[:, 0],
        "y_m": canonical[:, 1],
        "z_m": canonical[:, 2],
        "qw": quaternions[:, 0],
        "qx": quaternions[:, 1],
        "qy": quaternions[:, 2],
        "qz": quaternions[:, 3],
        "raw_x_m": raw_position[:, 0],
        "raw_y_m": raw_position[:, 1],
        "raw_z_m": raw_position[:, 2],
        "raw_qw": raw_quaternion[:, 0],
        "raw_qx": raw_quaternion[:, 1],
        "raw_qy": raw_quaternion[:, 2],
        "raw_qz": raw_quaternion[:, 3],
        "quaternion_order": "wxyz",
        "quaternion_conversion_status": "preserved_raw_not_basis_converted",
    }
    if table_name == "dense_reference":
        common.update(
            {
                "reference_source": "ADVIO_GROUND_TRUTH_POSE",
                "position_valid": position_valid,
                "orientation_valid": orientation_valid,
            }
        )
    else:
        common.update(
            {
                "tracking_valid": advio_arkit_tracking_validity(
                    position_valid,
                    orientation_valid,
                    sequence_number=sequence_number,
                ),
                "source": "ADVIO_ARKIT",
            }
        )
    return pd.DataFrame(common)


def _build_events(
    annotations: pd.DataFrame, *, sequence_number: int, origin_s: float
) -> pd.DataFrame:
    selected = annotations.loc[
        annotations["sequence_id"] == sequence_number
    ].sort_values("start_s", kind="stable")
    start_raw = selected["start_s"].to_numpy(dtype=float)
    end_raw = selected["end_s"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "segment_id": selected["segment_id"].astype("string"),
            "start_time_s": relative_seconds(
                start_raw, origin=origin_s, raw_units_per_second=1.0
            ),
            "end_time_s": relative_seconds(
                end_raw, origin=origin_s, raw_units_per_second=1.0
            ),
            "start_time_raw": start_raw,
            "end_time_raw": end_raw,
            "timestamp_raw_type": "advio_sequence_clock_seconds",
            "candidate_label": selected["manual_label"].astype("string"),
            "annotation_source": "manual_review_of_automatic_candidate",
            "qa_risk": "candidate_boundaries_not_frozen_and_not_exhaustive",
            "human_review_status": selected["annotation_status"].astype(
                "string"
            ),
            "direction": "unknown",
            "usable_as_ground_truth": False,
            "formal_ground_truth": False,
            "source_confidence": selected["confidence"].astype(float),
            "source_reason": selected["reason"].astype("string"),
            "source_notes": selected["notes"].astype("string"),
        }
    ).reset_index(drop=True)


def _source_paths(paths: Any, annotation_path: Path) -> dict[str, Path]:
    result = {
        name: path
        for name, path in paths.source_files().items()
        if path is not None
    }
    result["candidate_annotations"] = annotation_path
    return result


def _metadata(
    *,
    sequence_name: str,
    sequence_number: int,
    origin_s: float,
    source_manifest: dict[str, Any],
    artifacts: list[dict[str, Any]],
    git: dict[str, Any],
    config_hash: str,
    issues: list[str],
) -> dict[str, Any]:
    table_rows = {item["table_name"]: item["row_count"] for item in artifacts}
    table_inventory = {
        name: {
            "present": name in table_rows,
            "row_count": table_rows.get(name, 0),
            "path": TABLE_FILENAMES.get(name) if name in table_rows else None,
            "absence_reason": (
                None
                if name in table_rows
                else "ADVIO does not provide sparse anchors or anchor intervals"
            ),
        }
        for name in TABLE_FILENAMES
    }
    return {
        "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "sequence_id": sequence_name,
        "scenario_id": "not_provided",
        "building_id": "not_provided",
        "collection_run_id": sequence_name,
        "device_id": DEVICE_ID,
        "source_file_manifest": source_manifest,
        "source_manifest_hash": manifest_hash(source_manifest),
        "has_accelerometer": True,
        "has_gyroscope": True,
        "has_barometer": True,
        "has_dense_reference": True,
        "has_sparse_anchors": False,
        "has_vio": True,
        "raw_time_origin": {
            "value": origin_s,
            "unit": "s",
            "timestamp_type": "ADVIO shared sequence clock",
            "selection": "minimum first timestamp across converted raw streams",
        },
        "canonical_time_origin": {
            "value_s": 0.0,
            "rule": "timestamp_s = timestamp_raw - local_sequence_origin",
            "cross_dataset_clock_alignment": False,
        },
        "original_units": {
            "acceleration": "m/s2 (observed distribution; not g-scaled)",
            "angular_velocity": "rad/s",
            "pressure": "kPa",
            "vendor_relative_altitude": "m",
            "position": "m",
            "time": "s",
        },
        "canonical_units": {
            "acceleration": "m/s2",
            "angular_velocity": "rad/s",
            "pressure": "Pa",
            "position_elevation": "m",
            "time": "s",
        },
        "original_coordinate_frame": {
            "ground_truth": "right-handed, raw +Y up",
            "arkit": "right-handed, raw +Y up, independent origin/yaw",
            "imu": "unaltered Apple device frame",
        },
        "canonical_coordinate_frame": {
            "handedness": CANONICAL_HANDEDNESS,
            "vertical_axis": CANONICAL_VERTICAL_AXIS,
            "vertical_direction": "up_positive",
            "imu_status": "device frame preserved; no world rotation guessed",
        },
        "coordinate_transform_matrix": ADVIO_Y_UP_TO_CANONICAL_Z_UP.tolist(),
        "coordinate_transform_rule": (
            "p_canonical = R_source_to_canonical @ p_raw column vector"
        ),
        "transform_determinant": float(
            np.linalg.det(ADVIO_Y_UP_TO_CANONICAL_Z_UP)
        ),
        "quaternion_order": list(QUATERNION_ORDER),
        "quaternion_transform_direction": (
            "source wxyz retained; active/passive semantics unresolved, so no "
            "basis conversion or sign flip was applied"
        ),
        "pressure_conversion_rule": "pressure_pa = pressure_raw_kpa * 1000",
        "known_quality_issues": issues,
        "processing_code_commit": git["commit"],
        "processing_git_dirty": git["dirty"],
        "processing_config_hash": config_hash,
        "table_inventory": table_inventory,
        "annotation_policy": {
            "status": "candidate_qa_annotations",
            "usable_as_ground_truth": False,
            "mode_classifier_training_allowed": False,
            "direction": "unknown",
        },
        "vio_policy": {
            "tracking_valid": sequence_number != 23,
            "regular_vio_fusion_main_eval_eligible": sequence_number != 23,
            "tracking_failure_stress_test_candidate": sequence_number == 23,
            "final_split_frozen": False,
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
    data_root = Path(paths_config["advio_root"]).resolve(strict=True)
    annotation_path = Path(
        paths_config["advio_annotations_file"]
    ).resolve(strict=True)
    processed_root = (
        args.processed_root or Path(paths_config["processed_root"])
    ).resolve(strict=False)
    output_root = (
        args.output_root or Path(paths_config["output_root"])
    ).resolve(strict=False)
    if processed_root == data_root or data_root in processed_root.parents:
        raise ValueError("Processed root must not be inside the ADVIO raw root")
    processed_dataset_root = processed_root / "advio"
    audit_root = output_root / "audits"
    processed_dataset_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(
        paths_config, audit_root / "phase3_advio_paths_config_snapshot.yaml"
    )
    annotations = read_manual_annotations(annotation_path)
    repository = Path(__file__).resolve().parents[1]
    git = git_state(repository)
    config_hash = processing_config_hash([args.data_config])
    audit_counts = pd.read_csv(audit_root / "advio_sequence_report.csv").set_index(
        "sequence_name"
    )
    requested = args.sequence_id or discover_sequence_ids(data_root)
    sequence_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []

    for sequence_number in requested:
        paths, streams = load_sequence(data_root, sequence_number)
        sequence_name = paths.sequence_name
        destination = processed_dataset_root / sequence_name
        destination.mkdir(parents=True, exist_ok=True)
        source_paths = _source_paths(paths, annotation_path)
        before_manifest = hash_named_files(source_paths)
        origins = [
            float(frame["timestamp_s"].dropna().iloc[0])
            for frame in streams.values()
            if not frame.empty
        ]
        origin_s = min(origins)
        imu = _build_imu(
            streams["accelerometer"], streams["gyroscope"], origin_s=origin_s
        )
        barometer = _build_barometer(streams["barometer"], origin_s=origin_s)
        dense = _build_pose(
            streams["ground_truth_pose"],
            origin_s=origin_s,
            table_name="dense_reference",
            sequence_number=sequence_number,
        )
        vio = _build_pose(
            streams["arkit"],
            origin_s=origin_s,
            table_name="vio",
            sequence_number=sequence_number,
        )
        events = _build_events(
            annotations, sequence_number=sequence_number, origin_s=origin_s
        )
        frames = {
            "imu": imu,
            "barometer": barometer,
            "dense_reference": dense,
            "vio": vio,
            "events": events,
        }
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
                    "sequence_id": sequence_name,
                    **item,
                }
            )

        expected = audit_counts.loc[sequence_name]
        expected_counts = {
            "imu": int(expected["accelerometer_sample_count"])
            + int(expected["gyroscope_sample_count"]),
            "barometer": int(expected["barometer_sample_count"]),
            "dense_reference": int(expected["ground_truth_pose_sample_count"]),
            "vio": int(expected["arkit_sample_count"]),
            "events": int(expected["annotation_count"]),
        }
        for table_name, frame in frames.items():
            _add_validation(
                validation_rows,
                sequence_id=sequence_name,
                check=f"{table_name}_row_count_matches_phase1_audit",
                passed=len(frame) == expected_counts[table_name],
                expected=expected_counts[table_name],
                observed=len(frame),
            )
            quality = time_quality[table_name]
            _add_validation(
                validation_rows,
                sequence_id=sequence_name,
                check=f"{table_name}_timestamps_monotonic_finite",
                passed=(
                    quality["rollback_count"] == 0
                    and quality["nan_or_nonfinite_count"] == 0
                ),
                expected="rollback=0;nonfinite=0",
                observed=json.dumps(quality, sort_keys=True),
            )

        raw_acc = streams["accelerometer"][
            ["acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2"]
        ].to_numpy(dtype=float)
        converted_acc = imu.loc[
            imu["source_sensor_type"] == "ADVIO_ACCELEROMETER",
            ["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"],
        ].to_numpy(dtype=float)
        _add_validation(
            validation_rows,
            sequence_id=sequence_name,
            check="acceleration_not_rescaled_by_gravity",
            passed=np.array_equal(raw_acc, converted_acc),
            expected="identity m/s2 conversion",
            observed=float(np.max(np.abs(raw_acc - converted_acc))),
        )
        pressure_error = np.max(
            np.abs(
                barometer["pressure_pa"].to_numpy(dtype=float)
                - barometer["pressure_raw"].to_numpy(dtype=float) * 1000.0
            )
        )
        _add_validation(
            validation_rows,
            sequence_id=sequence_name,
            check="pressure_kpa_to_pa_exact",
            passed=pressure_error < 1e-9,
            expected="pressure_pa=pressure_raw*1000",
            observed=float(pressure_error),
        )
        z_error = np.max(
            np.abs(
                dense["z_m"].to_numpy(dtype=float)
                - dense["raw_y_m"].to_numpy(dtype=float)
            )
        )
        _add_validation(
            validation_rows,
            sequence_id=sequence_name,
            check="canonical_z_equals_raw_y_up",
            passed=z_error < 1e-12,
            expected="z_canonical=raw_y",
            observed=float(z_error),
        )
        quaternion_error = np.max(
            np.abs(
                dense[["qw", "qx", "qy", "qz"]].to_numpy(dtype=float)
                - dense[["raw_qw", "raw_qx", "raw_qy", "raw_qz"]].to_numpy(
                    dtype=float
                )
            )
        )
        _add_validation(
            validation_rows,
            sequence_id=sequence_name,
            check="quaternion_wxyz_preserved",
            passed=quaternion_error == 0.0,
            expected="source wxyz unchanged",
            observed=float(quaternion_error),
        )
        if sequence_number == 23:
            _add_validation(
                validation_rows,
                sequence_id=sequence_name,
                check="advio23_arkit_tracking_invalid",
                passed=not bool(vio["tracking_valid"].any()),
                expected=False,
                observed=bool(vio["tracking_valid"].any()),
                details="raw ARKit rows retained despite approximately 22.7 km divergence",
            )
        _add_validation(
            validation_rows,
            sequence_id=sequence_name,
            check="candidate_events_not_ground_truth",
            passed=(
                not bool(events["usable_as_ground_truth"].any())
                and set(events["direction"]) == {"unknown"}
            ),
            expected="usable=false;direction=unknown",
            observed=f"rows={len(events)}",
        )

        after_manifest = hash_named_files(source_paths)
        _add_validation(
            validation_rows,
            sequence_id=sequence_name,
            check="raw_source_files_unchanged",
            passed=before_manifest == after_manifest,
            expected=manifest_hash(before_manifest),
            observed=manifest_hash(after_manifest),
        )
        issues = [
            "ADVIO acceleration documentation conflicts with observed m/s2; identity conversion used",
            "121 event rows remain candidate QA annotations, not formal ground truth",
            "source quaternion wxyz retained without unverified basis conversion",
            "ground-truth fixpoints are not interpolated into dense reference",
        ]
        if sequence_number == 23:
            issues.append(
                "ARKit diverges by approximately 22.7 km; all VIO rows tracking_valid=false"
            )
        metadata = _metadata(
            sequence_name=sequence_name,
            sequence_number=sequence_number,
            origin_s=origin_s,
            source_manifest=before_manifest,
            artifacts=artifacts,
            git=git,
            config_hash=config_hash,
            issues=issues,
        )
        metadata_path = destination / "metadata.json"
        atomic_write_json(metadata, metadata_path)
        metadata_item = {
            "dataset_id": DATASET_ID,
            "sequence_id": sequence_name,
            "table_name": "metadata",
            "relative_path": "metadata.json",
            "row_count": 1,
            "column_count": len(metadata),
            "size_bytes": metadata_path.stat().st_size,
            "sha256": sha256_file(metadata_path),
            "compression": "none",
        }
        file_rows.append(metadata_item)
        sequence_size = sum(item["size_bytes"] for item in artifacts) + int(
            metadata_path.stat().st_size
        )
        sequence_rows.append(
            {
                "dataset_id": DATASET_ID,
                "sequence_id": sequence_name,
                "scenario_id": "not_provided",
                "building_id": "not_provided",
                "collection_run_id": sequence_name,
                "device_id": DEVICE_ID,
                "has_barometer": True,
                "has_dense_reference": True,
                "has_sparse_anchors": False,
                "has_vio": True,
                "imu_row_count": len(imu),
                "barometer_row_count": len(barometer),
                "dense_reference_row_count": len(dense),
                "anchor_row_count": 0,
                "anchor_interval_row_count": 0,
                "vio_row_count": len(vio),
                "event_row_count": len(events),
                "canonical_start_s": min(
                    quality["start_s"]
                    for quality in time_quality.values()
                    if quality["start_s"] is not None
                ),
                "canonical_end_s": max(
                    quality["end_s"]
                    for quality in time_quality.values()
                    if quality["end_s"] is not None
                ),
                "processed_size_bytes": sequence_size,
                "source_manifest_hash": manifest_hash(before_manifest),
                "validation_passed": True,
                "known_quality_issues": ";".join(issues),
            }
        )
        for path in source_paths.values():
            drop_file_cache(path)
        for item in artifacts:
            drop_file_cache(destination / item["relative_path"])
        del streams, imu, barometer, dense, vio, events, frames
        gc.collect()

    pd.DataFrame(sequence_rows).to_csv(
        audit_root / "processed_advio_sequence_report.csv", index=False
    )
    pd.DataFrame(file_rows).to_csv(
        audit_root / "processed_advio_file_manifest.csv", index=False
    )
    pd.DataFrame(validation_rows).to_csv(
        audit_root / "processed_advio_validation_report.csv", index=False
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
