#!/usr/bin/env python3
"""Audit real ADVIO files without modifying or repairing source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from barofusion.datasets.advio import (
    common_time_overlap,
    discover_sequence_ids,
    load_sequence,
    quaternion_norms,
    read_manual_annotations,
    source_file_metadata,
    stream_timing_stats,
)
from barofusion.utils.config import load_yaml_config, save_config_snapshot
from barofusion.utils.logging import configure_logging


AUDITED_STREAMS = (
    "accelerometer",
    "gyroscope",
    "barometer",
    "arkit",
    "ground_truth_pose",
    "ground_truth_fixpoints",
)
OVERLAP_STREAMS = (
    "accelerometer",
    "gyroscope",
    "barometer",
    "arkit",
    "ground_truth_pose",
)
TARGET_LABELS = {"stairs", "escalator", "elevator"}
LABEL_COLORS = {
    "stairs": "#d95f02",
    "escalator": "#1b9e77",
    "elevator": "#7570b3",
}
Y_UP_TO_Z_UP = [
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
]
Y_UP_TO_Z_UP_DETERMINANT = 1.0
SOURCE_TO_CANONICAL_RULE = "p_canonical = R_source_to_canonical @ p_raw"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-config",
        type=Path,
        default=Path("configs/paths.yaml"),
        help="Machine-local YAML containing ADVIO and output paths",
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--annotations-file", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--sequence",
        type=int,
        action="append",
        dest="sequences",
        help="Audit one sequence ID; repeat for multiple IDs",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write tabular and metadata outputs without PNG diagnostics",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def _configured_path(
    explicit: Path | None,
    config: dict[str, Any],
    key: str,
    *,
    optional: bool = False,
) -> Path | None:
    if explicit is not None:
        return explicit.expanduser().resolve(strict=False)
    value = config.get(key)
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing path setting: {key}")
    return Path(value).expanduser().resolve(strict=False)


def _ensure_separate_output(data_root: Path, output_root: Path) -> None:
    raw = data_root.resolve(strict=True)
    output = output_root.resolve(strict=False)
    if output == raw or raw in output.parents:
        raise ValueError("Output root must not be inside the read-only ADVIO root")


def _finite_range(values: pd.Series | np.ndarray) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return float("nan"), float("nan"), float("nan")
    minimum = float(np.min(array))
    maximum = float(np.max(array))
    return minimum, maximum, maximum - minimum


def _magnitude(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    return np.linalg.norm(frame[list(columns)].to_numpy(dtype=float), axis=1)


def _relative(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    finite = np.flatnonzero(np.isfinite(result))
    if finite.size:
        result -= result[finite[0]]
    return result


def _interpolated_correlation(
    reference_time: np.ndarray,
    reference_value: np.ndarray,
    observation_time: np.ndarray,
    observation_value: np.ndarray,
) -> float:
    ref_ok = np.isfinite(reference_time) & np.isfinite(reference_value)
    obs_ok = np.isfinite(observation_time) & np.isfinite(observation_value)
    if np.count_nonzero(ref_ok) < 2 or np.count_nonzero(obs_ok) < 3:
        return float("nan")
    ref_t = reference_time[ref_ok]
    ref_v = reference_value[ref_ok]
    order = np.argsort(ref_t)
    ref_t = ref_t[order]
    ref_v = ref_v[order]
    in_range = obs_ok & (observation_time >= ref_t[0]) & (
        observation_time <= ref_t[-1]
    )
    if np.count_nonzero(in_range) < 3:
        return float("nan")
    observed = observation_value[in_range]
    interpolated = np.interp(observation_time[in_range], ref_t, ref_v)
    if np.std(observed) <= 1e-12 or np.std(interpolated) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(interpolated, observed)[0, 1])


def _max_abs_step(frame: pd.DataFrame, column: str) -> float:
    values = frame[column].to_numpy(dtype=float)
    differences = np.diff(values)
    finite = differences[np.isfinite(differences)]
    return float(np.max(np.abs(finite))) if finite.size else float("nan")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    """Replace non-finite numeric values so emitted JSON remains standard."""

    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _git_state(repository: Path) -> dict[str, Any]:
    """Capture source provenance without changing repository state."""

    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _environment_metadata() -> dict[str, str]:
    """Record versions needed to reproduce the audit."""

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _coordinate_metadata() -> dict[str, Any]:
    return {
        "canonical": {
            "vertical_axis": "z",
            "vertical_direction": "up_positive",
            "handedness": "right_handed",
        },
        "ground_truth": {
            "translation_columns": ["x", "y", "z"],
            "raw_vertical_axis": "y",
            "raw_vertical_direction": "up_positive",
            "quaternion_order": ["w", "x", "y", "z"],
            "quaternion_scalar_position": "first",
            "quaternion_conversion_status": "preserved_raw_not_converted",
            "quaternion_conversion_rule": (
                "do not permute or sign-flip raw quaternion fields; establish "
                "active/passive pose semantics before any future conversion"
            ),
            "raw_handedness": "right_handed",
            "source_to_canonical_axis_matrix": Y_UP_TO_Z_UP,
            "matrix_convention": "left_multiply_column_vector",
            "matrix_determinant": Y_UP_TO_Z_UP_DETERMINANT,
            "transformation_rule": SOURCE_TO_CANONICAL_RULE,
            "axis_exchange": ["x_c=x_raw", "y_c=-z_raw", "z_c=y_raw"],
            "sign_flips": ["raw_z_to_canonical_minus_y"],
            "matrix_scope": "axis normalization only; origin and yaw are unchanged",
            "evidence": [
                "official ADVIO fixpoint/pose visualization helper",
                "official paper states vertical is gravity-aligned",
                "observed agreement of raw y with Apple relative altitude",
            ],
        },
        "arkit": {
            "translation_columns": ["x", "y", "z"],
            "raw_vertical_axis": "y",
            "raw_vertical_direction": "up_positive",
            "quaternion_order": ["w", "x", "y", "z"],
            "quaternion_scalar_position": "first",
            "quaternion_conversion_status": "preserved_raw_not_converted",
            "quaternion_conversion_rule": (
                "do not permute or sign-flip raw quaternion fields; establish "
                "active/passive pose semantics before any future conversion"
            ),
            "raw_handedness": "right_handed",
            "source_to_canonical_axis_matrix": Y_UP_TO_Z_UP,
            "matrix_convention": "left_multiply_column_vector",
            "matrix_determinant": Y_UP_TO_Z_UP_DETERMINANT,
            "transformation_rule": SOURCE_TO_CANONICAL_RULE,
            "axis_exchange": ["x_c=x_raw", "y_c=-z_raw", "z_c=y_raw"],
            "sign_flips": ["raw_z_to_canonical_minus_y"],
            "matrix_scope": (
                "axis normalization only; ARKit origin/yaw are not aligned "
                "to ground truth"
            ),
            "evidence": [
                "Apple ARKit right-handed world frame with y up",
                "official ADVIO helper interprets distributed pose tail as wxyz",
                "observed unit quaternion norms and vertical agreement",
            ],
        },
        "barometer": {
            "pressure_source_unit": "kPa",
            "pressure_canonical_unit": "Pa",
            "pressure_scale_to_canonical": 1000.0,
            "vendor_relative_altitude_unit": "m",
            "vendor_relative_altitude_direction": "up_positive",
            "vertical_projection": [0.0, 0.0, 1.0],
            "sign_flips": [],
        },
        "imu": {
            "frame": "unaltered Apple device frame",
            "world_transform_status": "unresolved_not_applied_in_phase_1",
            "axis_exchange": [],
            "sign_flips": [],
        },
    }


def _annotation_table(
    annotations: pd.DataFrame | None,
    pose_bounds: dict[int, tuple[float, float]],
) -> pd.DataFrame:
    if annotations is None:
        return pd.DataFrame(
            columns=[
                "segment_id",
                "sequence_id",
                "start_s",
                "end_s",
                "manual_label",
                "annotation_status",
                "within_pose_time",
                "target_vertical_mode",
            ]
        )
    result = annotations.copy()
    result["within_pose_time"] = [
        sequence_id in pose_bounds
        and start >= pose_bounds[sequence_id][0]
        and end <= pose_bounds[sequence_id][1]
        for sequence_id, start, end in zip(
            result["sequence_id"], result["start_s"], result["end_s"]
        )
    ]
    result["target_vertical_mode"] = result["manual_label"].isin(TARGET_LABELS)
    return result


def _plot_dt(axis: Any, frame: pd.DataFrame, label: str) -> None:
    times = frame["timestamp_s"].to_numpy(dtype=float)
    dt = np.diff(times)
    t = times[1:]
    valid = np.isfinite(t) & np.isfinite(dt) & (dt > 0)
    indices = np.flatnonzero(valid)
    if indices.size > 4000:
        indices = indices[np.linspace(0, indices.size - 1, 4000).astype(int)]
    if indices.size:
        axis.plot(t[indices], dt[indices], ".", markersize=1.2, label=label)


def _plot_sequence(
    sequence_name: str,
    streams: dict[str, pd.DataFrame],
    annotations: pd.DataFrame | None,
    destination: Path,
) -> None:
    accelerometer = streams["accelerometer"]
    gyroscope = streams["gyroscope"]
    barometer = streams["barometer"]
    arkit = streams["arkit"]
    pose = streams["ground_truth_pose"]

    figure, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(
        pose["timestamp_s"],
        _relative(pose["position_y_m"].to_numpy()),
        label="reference raw-y (up)",
        linewidth=1.0,
    )
    axes[0].plot(
        arkit["timestamp_s"],
        _relative(arkit["position_y_m"].to_numpy()),
        label="ARKit raw-y (up)",
        linewidth=0.8,
        alpha=0.8,
    )
    axes[0].plot(
        barometer["timestamp_s"],
        _relative(barometer["vendor_relative_altitude_m"].to_numpy()),
        "o-",
        label="vendor relative altitude",
        markersize=2.0,
        linewidth=0.8,
    )
    axes[0].set_ylabel("relative height [m]")
    axes[0].legend(loc="best", ncol=3, fontsize=8)
    axes[0].grid(alpha=0.25)

    if annotations is not None:
        for item in annotations.itertuples():
            color = LABEL_COLORS.get(item.manual_label)
            if color is not None:
                axes[0].axvspan(item.start_s, item.end_s, color=color, alpha=0.08)

    axes[1].plot(
        barometer["timestamp_s"],
        barometer["pressure_kpa"],
        "o-",
        markersize=2.0,
        linewidth=0.8,
    )
    axes[1].set_ylabel("pressure [kPa]")
    axes[1].grid(alpha=0.25)

    acc_norm = _magnitude(
        accelerometer, ("acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2")
    )
    gyro_norm = _magnitude(
        gyroscope, ("gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s")
    )
    axes[2].plot(
        accelerometer["timestamp_s"], acc_norm, linewidth=0.6, label="|acc|"
    )
    axes[2].set_ylabel("|acc| [m/s²]")
    gyro_axis = axes[2].twinx()
    gyro_axis.plot(
        gyroscope["timestamp_s"],
        gyro_norm,
        linewidth=0.5,
        color="#d95f02",
        alpha=0.7,
        label="|gyro|",
    )
    gyro_axis.set_ylabel("|gyro| [rad/s]")
    axes[2].grid(alpha=0.25)

    for name in OVERLAP_STREAMS:
        _plot_dt(axes[3], streams[name], name)
    axes[3].set_yscale("log")
    axes[3].set_ylabel("positive dt [s]")
    axes[3].set_xlabel("sequence time [s]")
    axes[3].legend(loc="best", ncol=3, fontsize=7)
    axes[3].grid(alpha=0.25)

    figure.suptitle(f"{sequence_name} Phase 1 audit")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def _audit_one(
    data_root: Path,
    sequence_id: int,
    annotations: pd.DataFrame | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, pd.DataFrame]]:
    paths, streams = load_sequence(data_root, sequence_id)
    row: dict[str, Any] = {
        "sequence_id": sequence_id,
        "sequence_name": paths.sequence_name,
    }
    stream_rows: list[dict[str, Any]] = []
    issues: list[str] = []
    for name in AUDITED_STREAMS:
        stats = stream_timing_stats(streams[name])
        stream_row = {
            "sequence_id": sequence_id,
            "sequence_name": paths.sequence_name,
            "stream": name,
            **asdict(stats),
        }
        stream_rows.append(stream_row)
        for field, value in asdict(stats).items():
            row[f"{name}_{field}"] = value
        if stats.duplicate_timestamp_count:
            issues.append(f"{name}:duplicate_timestamps")
        if stats.out_of_order_count:
            issues.append(f"{name}:out_of_order")
        if stats.nonfinite_cell_count:
            issues.append(f"{name}:nonfinite_values")

    overlap_start, overlap_end, overlap_duration = common_time_overlap(
        streams, names=OVERLAP_STREAMS
    )
    row.update(
        {
            "common_overlap_start_s": overlap_start,
            "common_overlap_end_s": overlap_end,
            "common_overlap_duration_s": overlap_duration,
        }
    )

    barometer = streams["barometer"]
    pose = streams["ground_truth_pose"]
    arkit = streams["arkit"]
    accelerometer = streams["accelerometer"]
    gyroscope = streams["gyroscope"]
    for prefix, values in (
        ("pressure_kpa", barometer["pressure_kpa"]),
        ("vendor_altitude_m", barometer["vendor_relative_altitude_m"]),
        ("reference_x_m", pose["position_x_m"]),
        ("reference_y_up_m", pose["position_y_m"]),
        ("reference_z_m", pose["position_z_m"]),
        ("arkit_x_m", arkit["position_x_m"]),
        ("arkit_y_up_m", arkit["position_y_m"]),
        ("arkit_z_m", arkit["position_z_m"]),
    ):
        minimum, maximum, value_range = _finite_range(values)
        row[f"{prefix}_min"] = minimum
        row[f"{prefix}_max"] = maximum
        row[f"{prefix}_range"] = value_range

    acc_norm = _magnitude(
        accelerometer, ("acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2")
    )
    gyro_norm = _magnitude(
        gyroscope, ("gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s")
    )
    row["acc_magnitude_median_m_s2"] = float(np.nanmedian(acc_norm))
    row["acc_magnitude_p95_m_s2"] = float(np.nanpercentile(acc_norm, 95))
    row["gyro_magnitude_median_rad_s"] = float(np.nanmedian(gyro_norm))
    row["vendor_vs_reference_y_correlation"] = _interpolated_correlation(
        pose["timestamp_s"].to_numpy(),
        pose["position_y_m"].to_numpy(),
        barometer["timestamp_s"].to_numpy(),
        barometer["vendor_relative_altitude_m"].to_numpy(),
    )
    row["arkit_y_vs_reference_y_correlation"] = _interpolated_correlation(
        pose["timestamp_s"].to_numpy(),
        pose["position_y_m"].to_numpy(),
        arkit["timestamp_s"].to_numpy(),
        arkit["position_y_m"].to_numpy(),
    )
    row["arkit_y_max_abs_step_m"] = _max_abs_step(arkit, "position_y_m")

    for prefix, frame in (("reference", pose), ("arkit", arkit)):
        norms = quaternion_norms(frame)
        row[f"{prefix}_quaternion_norm_median"] = float(np.nanmedian(norms))
        row[f"{prefix}_quaternion_norm_max_deviation"] = float(
            np.nanmax(np.abs(norms - 1.0))
        )
        if row[f"{prefix}_quaternion_norm_max_deviation"] > 0.01:
            issues.append(f"{prefix}:quaternion_norm")

    pressure_min = row["pressure_kpa_min"]
    pressure_max = row["pressure_kpa_max"]
    if not (80.0 <= pressure_min <= pressure_max <= 110.0):
        issues.append("barometer:pressure_outside_expected_kpa_range")
    if not (7.0 <= row["acc_magnitude_median_m_s2"] <= 13.0):
        issues.append("accelerometer:magnitude_not_m_s2_scale")
    if row["arkit_y_max_abs_step_m"] > 50.0:
        issues.append("arkit:vertical_jump_over_50m")
    if row["arkit_y_up_m_range"] > 100.0:
        issues.append("arkit:vertical_range_over_100m")

    arkit_tracking_valid = not (
        row["arkit_y_max_abs_step_m"] > 50.0
        or row["arkit_y_up_m_range"] > 100.0
    )
    row.update(
        {
            "arkit_tracking_valid": arkit_tracking_valid,
            "regular_vio_fusion_main_eval_eligible": arkit_tracking_valid,
            "tracking_failure_stress_test_candidate": not arkit_tracking_valid,
            "reference_height_valid": True,
            "height_model_training_eligible": True,
            "height_model_training_exclusion_reason": "",
        }
    )

    sequence_annotations = (
        None
        if annotations is None
        else annotations.loc[annotations["sequence_id"] == sequence_id].copy()
    )
    if sequence_annotations is not None:
        pose_start = row["ground_truth_pose_start_s"]
        pose_end = row["ground_truth_pose_end_s"]
        inside = (sequence_annotations["start_s"] >= pose_start) & (
            sequence_annotations["end_s"] <= pose_end
        )
        row["annotation_count"] = len(sequence_annotations)
        row["annotation_out_of_bounds_count"] = int((~inside).sum())
        for label in sorted(TARGET_LABELS | {"transition_or_walk", "unknown"}):
            row[f"annotation_{label}_count"] = int(
                (sequence_annotations["manual_label"] == label).sum()
            )
        if (~inside).any():
            issues.append("annotations:out_of_pose_time_bounds")
    else:
        row["annotation_count"] = 0
        row["annotation_out_of_bounds_count"] = 0

    row["audit_status"] = "warning" if issues else "pass"
    row["issues"] = ";".join(issues)
    metadata = {
        "metadata_schema_version": 2,
        "dataset": "ADVIO",
        "sequence_id": sequence_id,
        "sequence_name": paths.sequence_name,
        "raw_access_policy": "read_only",
        "source_files": source_file_metadata(paths),
        "coordinate_frames": _coordinate_metadata(),
        "modality_validity": {
            "global_sequence_exclusion": False,
            "pressure_valid": True,
            "imu_valid": True,
            "reference_height_valid": row["reference_height_valid"],
            "arkit_tracking_valid": row["arkit_tracking_valid"],
            "regular_vio_fusion_main_eval_eligible": row[
                "regular_vio_fusion_main_eval_eligible"
            ],
            "tracking_failure_stress_test_candidate": row[
                "tracking_failure_stress_test_candidate"
            ],
            "height_model_training_eligible": row[
                "height_model_training_eligible"
            ],
            "height_model_training_exclusion_reason": None,
            "height_model_training_policy": (
                "exclude only if a later audit confirms that the reference "
                "trajectory is abnormal"
            ),
        },
        "annotation_policy": {
            "status": "candidate_qa_annotations",
            "formal_ground_truth": False,
            "mode_classifier_training_allowed": False,
            "mode_classification_accuracy_reporting_allowed": False,
        },
        "time_policy": {
            "barometer_observed_rate_hz": row["barometer_rate_hz"],
            "event_count_horizon_equals_elapsed_seconds": False,
            "preserve_real_delta_t_in_phase_5": True,
        },
        "observed_statistics": {
            "reference_vertical_raw_axis": "y",
            "reference_vertical_range_m": row["reference_y_up_m_range"],
            "arkit_vertical_raw_axis": "y",
            "arkit_vertical_range_m": row["arkit_y_up_m_range"],
            "vendor_vs_reference_y_correlation": row[
                "vendor_vs_reference_y_correlation"
            ],
            "arkit_y_vs_reference_y_correlation": row[
                "arkit_y_vs_reference_y_correlation"
            ],
        },
        "audit_status": row["audit_status"],
        "issues": issues,
    }
    return row, stream_rows, metadata, streams


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(level=args.log_level)
    config = load_yaml_config(args.paths_config)
    data_root = _configured_path(args.data_root, config, "advio_root")
    output_root = _configured_path(args.output_root, config, "output_root")
    annotation_file = _configured_path(
        args.annotations_file,
        config,
        "advio_annotations_file",
        optional=True,
    )
    assert data_root is not None
    assert output_root is not None
    _ensure_separate_output(data_root, output_root)

    available = discover_sequence_ids(data_root)
    selected = available if args.sequences is None else sorted(set(args.sequences))
    missing = sorted(set(selected) - set(available))
    if missing:
        raise FileNotFoundError(f"Requested ADVIO sequences are missing: {missing}")

    annotations = (
        None
        if annotation_file is None
        else read_manual_annotations(annotation_file)
    )
    audit_root = output_root / "audits"
    plot_root = audit_root / "advio_plots"
    metadata_root = audit_root / "advio_metadata"
    audit_root.mkdir(parents=True, exist_ok=True)
    metadata_root.mkdir(parents=True, exist_ok=True)
    config_snapshot = save_config_snapshot(
        config, audit_root / "advio_paths_config_snapshot.yaml"
    )

    sequence_rows: list[dict[str, Any]] = []
    stream_rows: list[dict[str, Any]] = []
    pose_bounds: dict[int, tuple[float, float]] = {}
    for sequence_id in selected:
        row, rows, metadata, streams = _audit_one(
            data_root, sequence_id, annotations
        )
        sequence_rows.append(row)
        stream_rows.extend(rows)
        pose_bounds[sequence_id] = (
            row["ground_truth_pose_start_s"],
            row["ground_truth_pose_end_s"],
        )
        with (metadata_root / f"advio-{sequence_id:02d}.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(
                _json_ready(metadata), stream, indent=2, sort_keys=True, allow_nan=False
            )
            stream.write("\n")
        if not args.skip_plots:
            sequence_annotations = (
                None
                if annotations is None
                else annotations.loc[
                    annotations["sequence_id"] == sequence_id
                ]
            )
            _plot_sequence(
                f"advio-{sequence_id:02d}",
                streams,
                sequence_annotations,
                plot_root / f"advio-{sequence_id:02d}_audit.png",
            )

    sequence_report = pd.DataFrame(sequence_rows).sort_values("sequence_id")
    stream_report = pd.DataFrame(stream_rows).sort_values(
        ["sequence_id", "stream"]
    )
    annotation_report = _annotation_table(annotations, pose_bounds)
    sequence_path = audit_root / "advio_sequence_report.csv"
    stream_path = audit_root / "advio_stream_report.csv"
    annotation_path = audit_root / "advio_annotation_report.csv"
    sequence_report.to_csv(sequence_path, index=False)
    stream_report.to_csv(stream_path, index=False)
    annotation_report.to_csv(annotation_path, index=False)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "data_access_policy": "read_only",
        "available_sequence_ids": available,
        "audited_sequence_ids": selected,
        "sequence_count_available": len(available),
        "sequence_count_audited": len(selected),
        "annotation_file": None if annotation_file is None else str(annotation_file),
        "annotation_sha256": (
            None if annotation_file is None else _sha256(annotation_file)
        ),
        "annotation_row_count": 0 if annotations is None else len(annotations),
        "plots_written": not args.skip_plots,
        "seed_count": 0,
        "git": _git_state(Path.cwd()),
        "environment": _environment_metadata(),
        "config_snapshot": str(config_snapshot),
        "outputs": {
            "sequence_report": str(sequence_path),
            "stream_report": str(stream_path),
            "annotation_report": str(annotation_path),
            "metadata_root": str(metadata_root),
            "plot_root": None if args.skip_plots else str(plot_root),
        },
    }
    with (audit_root / "advio_audit_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")

    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
