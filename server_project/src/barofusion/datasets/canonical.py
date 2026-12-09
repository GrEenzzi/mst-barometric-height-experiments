"""Canonical Phase 3 storage contracts and lossless I/O helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CANONICAL_SCHEMA_VERSION = "barofusion_canonical_v1"
CANONICAL_VERTICAL_AXIS = "+Z"
CANONICAL_HANDEDNESS = "right_handed"
PARQUET_COMPRESSION = "zstd"

TABLE_FILENAMES = {
    "imu": "imu.parquet",
    "barometer": "barometer.parquet",
    "dense_reference": "dense_reference.parquet",
    "anchors": "anchors.parquet",
    "anchor_intervals": "anchor_intervals.parquet",
    "vio": "vio.parquet",
    "events": "events.parquet",
}

REQUIRED_METADATA_FIELDS = (
    "dataset_id",
    "sequence_id",
    "scenario_id",
    "building_id",
    "collection_run_id",
    "device_id",
    "source_file_manifest",
    "source_manifest_hash",
    "has_accelerometer",
    "has_gyroscope",
    "has_barometer",
    "has_dense_reference",
    "has_sparse_anchors",
    "has_vio",
    "raw_time_origin",
    "canonical_time_origin",
    "original_units",
    "canonical_units",
    "original_coordinate_frame",
    "canonical_coordinate_frame",
    "coordinate_transform_matrix",
    "transform_determinant",
    "quaternion_order",
    "pressure_conversion_rule",
    "known_quality_issues",
    "processing_code_commit",
    "processing_config_hash",
)

TABLE_REQUIRED_COLUMNS = {
    "imu": (
        "timestamp_s",
        "timestamp_raw",
        "acc_x_mps2",
        "acc_y_mps2",
        "acc_z_mps2",
        "gyro_x_rps",
        "gyro_y_rps",
        "gyro_z_rps",
        "acc_valid",
        "gyro_valid",
        "source_sensor_type",
        "quality_flags",
    ),
    "barometer": (
        "timestamp_s",
        "timestamp_raw",
        "pressure_raw",
        "pressure_raw_unit",
        "pressure_pa",
        "vendor_relative_altitude_m",
        "dt_s",
        "pressure_valid",
        "pressure_anomaly_flag",
        "anomaly_reason",
        "source_sensor_type",
    ),
    "dense_reference": (
        "timestamp_s",
        "x_m",
        "y_m",
        "z_m",
        "qw",
        "qx",
        "qy",
        "qz",
        "reference_source",
        "position_valid",
        "orientation_valid",
    ),
    "vio": (
        "timestamp_s",
        "x_m",
        "y_m",
        "z_m",
        "qw",
        "qx",
        "qy",
        "qz",
        "tracking_valid",
        "source",
    ),
    "anchors": (
        "anchor_index",
        "anchor_id",
        "timestamp_s",
        "timestamp_raw",
        "x_m",
        "y_m",
        "z_m",
        "floor_id",
        "anchor_source",
        "anchor_valid",
        "elevation_valid",
    ),
    "anchor_intervals": (
        "dataset_id",
        "scenario_id",
        "collection_run_id",
        "device_id",
        "start_anchor_index",
        "end_anchor_index",
        "start_timestamp_s",
        "end_timestamp_s",
        "delta_t_s",
        "start_z_m",
        "end_z_m",
        "delta_height_m",
        "is_adjacent",
        "is_non_overlapping_eval_interval",
        "interval_type",
        "pressure_start_index",
        "pressure_end_index",
        "imu_start_index",
        "imu_end_index",
        "pressure_sample_count",
        "imu_sample_count",
        "has_complete_pressure_coverage",
        "has_complete_imu_coverage",
        "validity_reason",
    ),
    "events": (
        "start_time_s",
        "end_time_s",
        "candidate_label",
        "annotation_source",
        "qa_risk",
        "human_review_status",
        "direction",
        "usable_as_ground_truth",
    ),
}


@dataclass(frozen=True)
class ParquetArtifact:
    """Manifest information for one canonical Parquet file."""

    table_name: str
    relative_path: str
    row_count: int
    column_count: int
    size_bytes: int
    sha256: str
    compression: str


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Hash a file without retaining its content in memory."""

    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def hash_named_files(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Build a stable source manifest for exactly the files consumed."""

    manifest: dict[str, dict[str, Any]] = {}
    for name, path in sorted(paths.items()):
        source = Path(path).resolve(strict=True)
        manifest[name] = {
            "filename": source.name,
            "size_bytes": source.stat().st_size,
            "sha256": sha256_file(source),
        }
    return manifest


def manifest_hash(manifest: Mapping[str, Any]) -> str:
    """Hash JSON-compatible metadata with deterministic serialization."""

    payload = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def processing_config_hash(paths: Sequence[str | Path]) -> str:
    """Hash tracked processing configuration files and their logical names."""

    digest = hashlib.sha256()
    for value in sorted(Path(path) for path in paths):
        digest.update(value.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_state(repository: str | Path) -> dict[str, Any]:
    """Return the commit and dirty flag used to create processed data."""

    root = Path(repository)

    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True
        ).strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if value is pd.NA:
        return None
    return value


def validate_metadata(metadata: Mapping[str, Any]) -> None:
    missing = sorted(set(REQUIRED_METADATA_FIELDS) - set(metadata))
    if missing:
        raise ValueError(f"Canonical metadata fields missing: {missing}")
    matrix = np.asarray(metadata["coordinate_transform_matrix"], dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("coordinate_transform_matrix must be 3x3")
    determinant = float(np.linalg.det(matrix))
    if not np.isclose(determinant, metadata["transform_determinant"]):
        raise ValueError("Recorded transform determinant does not match matrix")
    if not np.isclose(determinant, 1.0):
        raise ValueError("Canonical coordinate transform must have det +1")
    if list(metadata["quaternion_order"]) != ["w", "x", "y", "z"]:
        raise ValueError("Canonical metadata must retain wxyz quaternion order")


def atomic_write_json(payload: Mapping[str, Any], destination: str | Path) -> None:
    """Validate and atomically write sequence metadata."""

    validate_metadata(payload)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(_json_ready(payload), stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def timestamp_validation(values: Sequence[float]) -> dict[str, Any]:
    """Describe time quality without removing duplicates or repairing order."""

    timestamps = np.asarray(values, dtype=float)
    finite = np.isfinite(timestamps)
    differences = np.diff(timestamps)
    positive = differences[np.isfinite(differences) & (differences > 0)]
    return {
        "sample_count": int(timestamps.size),
        "nan_or_nonfinite_count": int(np.count_nonzero(~finite)),
        "duplicate_count": int(np.count_nonzero(differences == 0)),
        "rollback_count": int(np.count_nonzero(differences < 0)),
        "start_s": float(timestamps[0]) if timestamps.size else None,
        "end_s": float(timestamps[-1]) if timestamps.size else None,
        "dt_median_s": float(np.median(positive)) if positive.size else None,
        "dt_p95_s": (
            float(np.percentile(positive, 95)) if positive.size else None
        ),
        "dt_max_s": float(np.max(positive)) if positive.size else None,
    }


def validate_table(table_name: str, frame: pd.DataFrame) -> dict[str, Any]:
    """Validate required columns and monotonic canonical time fields."""

    if table_name not in TABLE_REQUIRED_COLUMNS:
        raise ValueError(f"Unknown canonical table: {table_name}")
    missing = sorted(set(TABLE_REQUIRED_COLUMNS[table_name]) - set(frame.columns))
    if missing:
        raise ValueError(f"{table_name} columns missing: {missing}")
    time_column = "timestamp_s"
    if table_name == "events":
        time_column = "start_time_s"
    elif table_name == "anchor_intervals":
        time_column = "start_timestamp_s"
    quality = timestamp_validation(frame[time_column].to_numpy(dtype=float))
    if quality["nan_or_nonfinite_count"]:
        raise ValueError(f"{table_name} has non-finite canonical timestamps")
    if quality["rollback_count"]:
        raise ValueError(f"{table_name} canonical timestamps are not monotonic")
    if table_name == "events" and not (
        frame["end_time_s"].to_numpy(dtype=float)
        > frame["start_time_s"].to_numpy(dtype=float)
    ).all():
        raise ValueError("events must have positive duration")
    if table_name == "anchor_intervals" and not (
        frame["end_timestamp_s"].to_numpy(dtype=float)
        > frame["start_timestamp_s"].to_numpy(dtype=float)
    ).all():
        raise ValueError("anchor intervals must have positive duration")
    return quality


def write_parquet(
    frame: pd.DataFrame,
    destination: str | Path,
    *,
    table_name: str,
    sequence_root: str | Path,
    compression: str = PARQUET_COMPRESSION,
) -> tuple[ParquetArtifact, dict[str, Any]]:
    """Validate, atomically write, and round-trip-check one Parquet table."""

    quality = validate_table(table_name, frame)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(
        table,
        temporary,
        compression=compression,
        use_dictionary=True,
        write_statistics=True,
    )
    temporary.replace(path)
    parquet_file = pq.ParquetFile(path)
    if parquet_file.metadata.num_rows != len(frame):
        raise ValueError(f"Parquet row-count mismatch: {path}")
    if parquet_file.schema_arrow.names != list(frame.columns):
        raise ValueError(f"Parquet column-order mismatch: {path}")
    artifact = ParquetArtifact(
        table_name=table_name,
        relative_path=str(path.relative_to(Path(sequence_root))),
        row_count=len(frame),
        column_count=len(frame.columns),
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
        compression=compression,
    )
    return artifact, quality


def artifact_dict(artifact: ParquetArtifact) -> dict[str, Any]:
    return asdict(artifact)


def drop_file_cache(path: str | Path) -> None:
    """Best-effort cache hint for large files in the 2 GiB server cgroup."""

    if not hasattr(os, "posix_fadvise"):
        return
    try:
        descriptor = os.open(Path(path), os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    except OSError:
        pass
