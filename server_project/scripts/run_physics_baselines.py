#!/usr/bin/env python3
"""Run Phase-4 deterministic physical baselines on canonical data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.evaluation.height_metrics import height_change_metrics
from barofusion.evaluation.statistics import grouped_bootstrap_ci
from barofusion.physics.barometric_height import (
    advio_vendor_delta_height,
    hypsometric_delta_height,
    standard_atmosphere_delta_height,
)
from barofusion.physics.calibration import (
    FrozenCalibration,
    apply_frozen_to_test,
    fit_scale_only,
    fit_scale_plus_drift,
)
from barofusion.physics.filters import filter_pressure

FILTER_WINDOW_S = 2.0
EVENT_HORIZONS = (1, 2, 4, 8)
TIME_HORIZONS_S = (2.0, 4.0, 8.0, 16.0)
BOOTSTRAP_SEED = 20260728
BOOTSTRAP_RESAMPLES = 2000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/phase4.yaml")
    return parser.parse_args()


def load_machine_paths() -> dict[str, Any]:
    path = PROJECT_ROOT / "configs/paths.yaml"
    with path.open() as handle:
        return yaml.safe_load(handle)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_signature(root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    files = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        checksum = file_sha256(path)
        size = path.stat().st_size
        digest.update(f"{relative}\t{size}\t{checksum}\n".encode())
        files.append({"path": relative, "size_bytes": size, "sha256": checksum})
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": int(sum(item["size_bytes"] for item in files)),
        "tree_sha256": digest.hexdigest(),
        "files": files,
    }


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def sequence_equal_weights(frame: pd.DataFrame, group_column: str) -> np.ndarray:
    counts = frame.groupby(group_column)[group_column].transform("size")
    return (1.0 / counts.to_numpy(float)).astype(float)


def imu_interval_statistics(
    sequence_dir: Path,
    start_s: np.ndarray,
    end_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    imu = pd.read_parquet(
        sequence_dir / "imu.parquet",
        columns=["timestamp_s", "acc_x_mps2", "acc_y_mps2", "acc_z_mps2", "acc_valid"],
    )
    imu = imu.loc[imu["acc_valid"].fillna(False)].dropna(
        subset=["timestamp_s", "acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]
    )
    time = imu["timestamp_s"].to_numpy(float)
    magnitude = np.sqrt(
        np.square(imu[["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]].to_numpy(float)).sum(axis=1)
    )
    left = np.searchsorted(time, start_s, side="left")
    right = np.searchsorted(time, end_s, side="right")
    count = right - left
    prefix = np.concatenate([[0.0], np.cumsum(magnitude)])
    prefix_sq = np.concatenate([[0.0], np.cumsum(magnitude * magnitude)])
    total = prefix[right] - prefix[left]
    total_sq = prefix_sq[right] - prefix_sq[left]
    mean = np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)
    variance = np.divide(
        total_sq, count, out=np.full(len(count), np.nan), where=count > 0
    ) - mean * mean
    std = np.sqrt(np.maximum(variance, 0.0))
    return mean, std, count


def pressure_timing_features(barometer: pd.DataFrame) -> tuple[float, float]:
    dt = np.diff(barometer["timestamp_s"].to_numpy(float))
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if not len(dt):
        return float("nan"), float("nan")
    return float(1.0 / np.median(dt)), float(np.std(dt))


def add_model_rows(
    base: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    *,
    calibration_protocol: str = "fixed_constants",
    fold_id: str = "none",
    scale_a: float = 1.0,
    drift_b_mps: float = 0.0,
) -> list[pd.DataFrame]:
    rows = []
    for model, prediction in predictions.items():
        frame = base.copy()
        frame["model"] = model
        frame["predicted_delta_m"] = prediction
        frame["residual_m"] = prediction - frame["reference_delta_m"].to_numpy(float)
        frame["absolute_error_m"] = np.abs(frame["residual_m"])
        frame["calibration_protocol"] = calibration_protocol
        frame["fold_id"] = fold_id
        frame["scale_a"] = scale_a
        frame["drift_b_mps"] = drift_b_mps
        rows.append(frame)
    return rows


def make_advio_base(
    sequence_dir: Path,
    sequence_id: str,
    barometer: pd.DataFrame,
    reference_z: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
    protocol: str,
    horizon: float,
) -> pd.DataFrame:
    time = barometer["timestamp_s"].to_numpy(float)
    pressure = barometer["pressure_pa"].to_numpy(float)
    start_time = time[start_index]
    end_time = time[end_index]
    imu_mean, imu_std, imu_count = imu_interval_statistics(
        sequence_dir, start_time, end_time
    )
    rate, jitter = pressure_timing_features(barometer)
    frame = pd.DataFrame(
        {
            "dataset_id": "ADVIO",
            "sequence_id": sequence_id,
            "scenario_id": "not_provided",
            "building_id": "not_provided",
            "collection_run_id": sequence_id,
            "device_id": "Apple_iPhone_6S",
            "interval_family": protocol,
            "evaluation_protocol": protocol,
            "horizon": horizon,
            "start_index": start_index,
            "end_index": end_index,
            "start_timestamp_s": start_time,
            "end_timestamp_s": end_time,
            "delta_t_s": end_time - start_time,
            "pressure_start_pa": pressure[start_index],
            "pressure_end_pa": pressure[end_index],
            "pressure_delta_pa": pressure[end_index] - pressure[start_index],
            "absolute_pressure_pa": (pressure[end_index] + pressure[start_index]) / 2,
            "physical_delta_m": hypsometric_delta_height(
                pressure[start_index], pressure[end_index]
            ),
            "reference_delta_m": reference_z[end_index] - reference_z[start_index],
            "vertical_displacement_abs_m": np.abs(
                reference_z[end_index] - reference_z[start_index]
            ),
            "pressure_sample_count": end_index - start_index + 1,
            "pressure_sampling_rate_hz": rate,
            "pressure_dt_jitter_s": jitter,
            "sequence_elapsed_time_s": end_time,
            "contains_pressure_anomaly": False,
            "imu_acc_mag_mean_mps2": imu_mean,
            "imu_acc_mag_std_mps2": imu_std,
            "imu_sample_count": imu_count,
            "independent_test_sample": protocol == "event_count" and horizon == 1,
            "candidate_annotation_used": False,
        }
    )
    return frame


def load_advio(
    root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    detail_rows: list[pd.DataFrame] = []
    eligibility_rows: list[dict[str, Any]] = []
    sequence_cache: dict[str, dict[str, Any]] = {}
    for sequence_dir in sorted((root / "advio").iterdir()):
        metadata = json.loads((sequence_dir / "metadata.json").read_text())
        sequence_id = metadata["sequence_id"]
        barometer = pd.read_parquet(sequence_dir / "barometer.parquet")
        barometer = barometer.loc[barometer["pressure_valid"].fillna(False)].copy()
        reference = pd.read_parquet(
            sequence_dir / "dense_reference.parquet",
            columns=["timestamp_s", "z_m", "position_valid"],
        )
        reference = reference.loc[reference["position_valid"].fillna(False)].dropna()
        inside = barometer["timestamp_s"].between(
            reference["timestamp_s"].min(), reference["timestamp_s"].max()
        )
        barometer = barometer.loc[inside].reset_index(drop=True)
        time = barometer["timestamp_s"].to_numpy(float)
        pressure = barometer["pressure_pa"].to_numpy(float)
        reference_z = np.interp(
            time,
            reference["timestamp_s"].to_numpy(float),
            reference["z_m"].to_numpy(float),
        )
        filtered = {
            method: filter_pressure(
                time, pressure, method=method, window_s=FILTER_WINDOW_S
            )
            for method in ("raw", "moving_average", "median")
        }
        vendor = barometer["vendor_relative_altitude_m"].to_numpy(float)
        all_protocols: list[tuple[str, float, np.ndarray, np.ndarray]] = []
        for horizon in EVENT_HORIZONS:
            start = np.arange(0, len(barometer) - horizon, dtype=int)
            all_protocols.append(("event_count", float(horizon), start, start + horizon))
        for horizon_s in TIME_HORIZONS_S:
            start = np.arange(len(barometer), dtype=int)
            end = np.searchsorted(time, time + horizon_s, side="left")
            valid = end < len(barometer)
            all_protocols.append(
                ("time_duration", horizon_s, start[valid], end[valid])
            )
        all_protocols.append(
            (
                "accumulated_sequence",
                float("nan"),
                np.zeros(max(len(barometer) - 1, 0), dtype=int),
                np.arange(1, len(barometer), dtype=int),
            )
        )
        all_protocols.append(
            (
                "terminal_net_height",
                float("nan"),
                np.array([0], dtype=int),
                np.array([len(barometer) - 1], dtype=int),
            )
        )
        for protocol, horizon, start, end in all_protocols:
            if not len(start):
                continue
            base = make_advio_base(
                sequence_dir,
                sequence_id,
                barometer,
                reference_z,
                start,
                end,
                protocol,
                horizon,
            )
            predictions = {
                "hypsometric_raw": hypsometric_delta_height(
                    filtered["raw"][start], filtered["raw"][end]
                ),
                "standard_atmosphere_raw": standard_atmosphere_delta_height(
                    filtered["raw"][start], filtered["raw"][end]
                ),
                "hypsometric_moving_average_2s": hypsometric_delta_height(
                    filtered["moving_average"][start], filtered["moving_average"][end]
                ),
                "hypsometric_median_2s": hypsometric_delta_height(
                    filtered["median"][start], filtered["median"][end]
                ),
                "advio_vendor_relative_altitude": advio_vendor_delta_height(
                    vendor, start, end, dataset_id="ADVIO"
                ),
            }
            detail_rows.extend(add_model_rows(base, predictions))
        dt = np.diff(time)
        eligibility_rows.append(
            {
                "dataset_id": "ADVIO",
                "sequence_id": sequence_id,
                "scenario_id": "not_provided",
                "collection_run_id": sequence_id,
                "device_id": "Apple_iPhone_6S",
                "has_barometer": True,
                "has_dense_reference": True,
                "barometer_sample_count": len(barometer),
                "barometer_rate_hz": (
                    float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else np.nan
                ),
                "reference_z_range_m": float(reference_z.max() - reference_z.min()),
                "reference_terminal_delta_m": float(reference_z[-1] - reference_z[0]),
                "valid_adjacent_supervision_count": max(len(barometer) - 1, 0),
                "height_baseline_main_eligible": len(barometer) >= 2,
                "eligibility_reason": "pressure_and_dense_reference_valid",
                "vio_used": False,
                "special_policy": (
                    "ADVIO-23 pressure/reference retained; ARKit excluded"
                    if sequence_id == "advio-23"
                    else ""
                ),
            }
        )
        sequence_cache[sequence_id] = {
            "time": time,
            "reference_z": reference_z,
            "pressure": pressure,
        }
    return (
        pd.concat(detail_rows, ignore_index=True),
        pd.DataFrame(eligibility_rows),
        sequence_cache,
    )


def metric_record(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["start_timestamp_s", "end_timestamp_s"])
    endpoint = float(ordered["residual_m"].iloc[-1])
    prediction = ordered["predicted_delta_m"].to_numpy(float)
    reference = ordered["reference_delta_m"].to_numpy(float)
    metrics = height_change_metrics(
        prediction,
        reference,
        duration_s=ordered["delta_t_s"].to_numpy(float),
        endpoint_net_error_m=endpoint,
    )
    meaningful = np.abs(reference) >= 0.25
    metrics["n_direction_intervals_abs_ref_ge_0_25m"] = int(meaningful.sum())
    metrics["direction_accuracy_abs_ref_ge_0_25m"] = (
        float(np.mean(np.sign(prediction[meaningful]) == np.sign(reference[meaningful])))
        if np.any(meaningful)
        else np.nan
    )
    dt = ordered["delta_t_s"].to_numpy(float)
    metrics.update(
        {
            "actual_delta_t_min_s": float(np.min(dt)),
            "actual_delta_t_median_s": float(np.median(dt)),
            "actual_delta_t_p95_s": float(np.percentile(dt, 95)),
            "actual_delta_t_max_s": float(np.max(dt)),
            "per_unit_drift_m_per_min": (
                endpoint / (float(ordered["end_timestamp_s"].max()) / 60.0)
                if ordered["end_timestamp_s"].max() > 0
                else np.nan
            ),
        }
    )
    return metrics


def advio_metrics(detail: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "sequence_id",
        "model",
        "evaluation_protocol",
        "horizon",
        "calibration_protocol",
        "fold_id",
        "scale_a",
        "drift_b_mps",
    ]
    rows = []
    for values, frame in detail.groupby(keys, dropna=False, sort=True):
        row = dict(zip(keys, values, strict=True))
        row.update(metric_record(frame))
        row["dataset_id"] = "ADVIO"
        row["statistical_unit"] = "complete_sequence"
        row["closure_applicable"] = bool(
            frame["evaluation_protocol"].iloc[0] == "terminal_net_height"
            and abs(frame["reference_delta_m"].iloc[-1]) <= 1.0
        )
        row["candidate_annotation_used"] = False
        rows.append(row)
    return pd.DataFrame(rows)


def fit_two_calibrations(
    train: pd.DataFrame, group_column: str
) -> list[FrozenCalibration]:
    weights = sequence_equal_weights(train, group_column)
    groups = sorted(train[group_column].astype(str).unique())
    return [
        fit_scale_only(
            train["physical_delta_m"],
            train["reference_delta_m"],
            train_groups=groups,
            sample_weight=weights,
        ),
        fit_scale_plus_drift(
            train["physical_delta_m"],
            train["reference_delta_m"],
            train["delta_t_s"],
            train_groups=groups,
            sample_weight=weights,
        ),
    ]


def calibrate_advio(
    detail: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    raw = detail.loc[detail["model"] == "hypsometric_raw"].copy()
    training_base = raw.loc[
        (raw["evaluation_protocol"] == "event_count") & (raw["horizon"] == 1)
    ].copy()
    splitter = GroupKFold(n_splits=5)
    calibrated: list[pd.DataFrame] = []
    parameters: list[dict[str, Any]] = []
    assignments: dict[str, int] = {}
    groups = training_base["sequence_id"].to_numpy(str)
    for fold, (train_index, test_index) in enumerate(
        splitter.split(training_base, groups=groups)
    ):
        train = training_base.iloc[train_index]
        test_sequences = sorted(
            training_base.iloc[test_index]["sequence_id"].astype(str).unique()
        )
        train_sequences = sorted(train["sequence_id"].astype(str).unique())
        for sequence in test_sequences:
            assignments[sequence] = fold
        test = raw.loc[raw["sequence_id"].isin(test_sequences)]
        for calibration in fit_two_calibrations(train, "sequence_id"):
            prediction = apply_frozen_to_test(
                calibration,
                test["physical_delta_m"],
                test["delta_t_s"],
                test_groups=test_sequences,
            )
            frame = test.copy()
            suffix = (
                "scale_calibrated"
                if calibration.model == "scale_only"
                else "scale_drift_calibrated"
            )
            frame["model"] = f"hypsometric_{suffix}"
            frame["predicted_delta_m"] = prediction
            frame["residual_m"] = prediction - frame["reference_delta_m"]
            frame["absolute_error_m"] = np.abs(frame["residual_m"])
            frame["calibration_protocol"] = "provisional_advio_groupkfold_5"
            frame["fold_id"] = str(fold)
            frame["scale_a"] = calibration.scale_a
            frame["drift_b_mps"] = calibration.drift_b_mps
            calibrated.append(frame)
            record = calibration.to_dict()
            record.update(
                {
                    "dataset": "ADVIO",
                    "evaluation": "provisional_groupkfold_5",
                    "fold_id": fold,
                    "test_groups": "|".join(test_sequences),
                    "train_groups": "|".join(train_sequences),
                }
            )
            parameters.append(record)
    return pd.concat(calibrated, ignore_index=True), parameters, assignments


def make_perfloc_family(
    sequence_dir: Path,
    metadata: dict[str, Any],
    intervals: pd.DataFrame,
    barometer: pd.DataFrame,
    family: str,
    methods: Iterable[str],
) -> list[pd.DataFrame]:
    start = intervals["pressure_start_index"].to_numpy(int)
    end = intervals["pressure_end_index"].to_numpy(int)
    if np.any(start < 0) or np.any(end >= len(barometer)) or np.any(end < start):
        raise ValueError(f"pressure interval indices out of range: {sequence_dir.name}")
    time = barometer["timestamp_s"].to_numpy(float)
    raw_pressure = barometer["pressure_pa"].to_numpy(float)
    pressure = {
        method: filter_pressure(
            time, raw_pressure, method=method, window_s=FILTER_WINDOW_S
        )
        for method in methods
    }
    start_time = intervals["start_timestamp_s"].to_numpy(float)
    end_time = intervals["end_timestamp_s"].to_numpy(float)
    if family == "all_valid_anchor_pairs":
        imu_mean = np.full(len(intervals), np.nan)
        imu_std = np.full(len(intervals), np.nan)
        imu_count = intervals["imu_sample_count"].to_numpy(int)
    else:
        imu_mean, imu_std, imu_count = imu_interval_statistics(
            sequence_dir, start_time, end_time
        )
    rate, jitter = pressure_timing_features(barometer)
    base = pd.DataFrame(
        {
            "dataset_id": "PerfLoc",
            "sequence_id": metadata["sequence_id"],
            "scenario_id": metadata["scenario_id"],
            "building_id": metadata["building_id"],
            "collection_run_id": metadata["collection_run_id"],
            "device_id": metadata["device_id"],
            "interval_family": family,
            "evaluation_protocol": family,
            "horizon": np.nan,
            "start_index": intervals["start_anchor_index"].to_numpy(int),
            "end_index": intervals["end_anchor_index"].to_numpy(int),
            "start_timestamp_s": start_time,
            "end_timestamp_s": end_time,
            "delta_t_s": intervals["delta_t_s"].to_numpy(float),
            "pressure_start_pa": raw_pressure[start],
            "pressure_end_pa": raw_pressure[end],
            "pressure_delta_pa": raw_pressure[end] - raw_pressure[start],
            "absolute_pressure_pa": (raw_pressure[end] + raw_pressure[start]) / 2,
            "physical_delta_m": hypsometric_delta_height(
                raw_pressure[start], raw_pressure[end]
            ),
            "reference_delta_m": intervals["delta_height_m"].to_numpy(float),
            "vertical_displacement_abs_m": np.abs(
                intervals["delta_height_m"].to_numpy(float)
            ),
            "pressure_sample_count": intervals["pressure_sample_count"].to_numpy(int),
            "pressure_sampling_rate_hz": rate,
            "pressure_dt_jitter_s": jitter,
            "sequence_elapsed_time_s": end_time,
            "contains_pressure_anomaly": intervals[
                "contains_pressure_anomaly"
            ].to_numpy(bool),
            "imu_acc_mag_mean_mps2": imu_mean,
            "imu_acc_mag_std_mps2": imu_std,
            "imu_sample_count": imu_count,
            "independent_test_sample": (
                family == "non_overlapping_eval_intervals"
            ),
            "candidate_annotation_used": False,
        }
    )
    predictions: dict[str, np.ndarray] = {}
    for method in methods:
        if method == "raw":
            predictions["hypsometric_raw"] = hypsometric_delta_height(
                pressure[method][start], pressure[method][end]
            )
            if family != "all_valid_anchor_pairs":
                predictions["standard_atmosphere_raw"] = (
                    standard_atmosphere_delta_height(
                        pressure[method][start], pressure[method][end]
                    )
                )
        elif family != "all_valid_anchor_pairs":
            predictions[f"hypsometric_{method}_2s"] = hypsometric_delta_height(
                pressure[method][start], pressure[method][end]
            )
    return add_model_rows(base, predictions)


def load_perfloc(
    root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail_rows: list[pd.DataFrame] = []
    eligibility_rows: list[dict[str, Any]] = []
    for sequence_dir in sorted((root / "perfloc").iterdir()):
        metadata = json.loads((sequence_dir / "metadata.json").read_text())
        intervals = pd.read_parquet(sequence_dir / "anchor_intervals.parquet")
        core = (
            intervals["core_fusion_eligible"].fillna(False)
            & intervals["has_complete_pressure_coverage"].fillna(False)
            & intervals["has_complete_imu_coverage"].fillna(False)
            & (intervals["delta_height_m"].abs() > 0)
        )
        adjacent = intervals.loc[core & intervals["is_adjacent"]].copy()
        nonoverlap = intervals.loc[
            core & intervals["is_non_overlapping_eval_interval"]
        ].copy()
        all_pairs = intervals.loc[core & intervals["is_all_valid_anchor_pair"]].copy()
        has_barometer = bool(metadata["has_barometer"])
        anomaly_count = 0
        if has_barometer:
            barometer = pd.read_parquet(sequence_dir / "barometer.parquet")
            anomaly_count = int(barometer["pressure_anomaly_flag"].sum())
            detail_rows.extend(
                make_perfloc_family(
                    sequence_dir,
                    metadata,
                    adjacent,
                    barometer,
                    "adjacent_anchor_intervals",
                    ("raw", "moving_average", "median"),
                )
            )
            detail_rows.extend(
                make_perfloc_family(
                    sequence_dir,
                    metadata,
                    nonoverlap,
                    barometer,
                    "non_overlapping_eval_intervals",
                    ("raw", "moving_average", "median"),
                )
            )
            detail_rows.extend(
                make_perfloc_family(
                    sequence_dir,
                    metadata,
                    all_pairs,
                    barometer,
                    "all_valid_anchor_pairs",
                    ("raw",),
                )
            )
        eligibility_rows.append(
            {
                "dataset_id": "PerfLoc",
                "sequence_id": metadata["sequence_id"],
                "scenario_id": metadata["scenario_id"],
                "collection_run_id": metadata["collection_run_id"],
                "device_id": metadata["device_id"],
                "has_barometer": has_barometer,
                "has_dense_reference": False,
                "barometer_sample_count": (
                    len(pd.read_parquet(sequence_dir / "barometer.parquet"))
                    if has_barometer
                    else 0
                ),
                "barometer_rate_hz": np.nan,
                "reference_z_range_m": np.nan,
                "reference_terminal_delta_m": np.nan,
                "valid_adjacent_supervision_count": len(adjacent),
                "valid_nonoverlap_supervision_count": len(nonoverlap),
                "valid_all_pairs_count": len(all_pairs),
                "pressure_anomaly_count": anomaly_count,
                "height_baseline_main_eligible": has_barometer and len(nonoverlap) > 0,
                "eligibility_reason": (
                    "barometer_and_valid_sparse_intervals"
                    if has_barometer
                    else "OnePlus_missing_barometer_retained_for_extensions_only"
                ),
                "vio_used": False,
                "special_policy": (
                    "raw anomalies retained and flagged; filtering/exclusion sensitivity"
                    if anomaly_count
                    else ("no pressure imputation" if not has_barometer else "")
                ),
            }
        )
    return pd.concat(detail_rows, ignore_index=True), pd.DataFrame(eligibility_rows)


def perfloc_metrics(detail: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    scopes = {
        "device": ["scenario_id", "collection_run_id", "device_id"],
        "collection_run": ["scenario_id", "collection_run_id"],
        "scenario": ["scenario_id"],
    }
    base_keys = [
        "interval_family",
        "model",
        "calibration_protocol",
        "fold_id",
        "scale_a",
        "drift_b_mps",
    ]
    for scope, scope_keys in scopes.items():
        keys = scope_keys + base_keys
        for values, frame in detail.groupby(keys, dropna=False, sort=True):
            row = dict(zip(keys, values, strict=True))
            row.update(metric_record(frame))
            row["dataset_id"] = "PerfLoc"
            row["metrics_scope"] = scope
            row["statistical_unit"] = (
                "clustered_collection_run_device_nonoverlap"
                if row["interval_family"] == "non_overlapping_eval_intervals"
                else (
                    "descriptive_correlated_all_pairs"
                    if row["interval_family"] == "all_valid_anchor_pairs"
                    else "collection_run_device_adjacent_intervals"
                )
            )
            row["all_pairs_independent_claim"] = False
            rows.append(row)
    result = pd.DataFrame(rows)
    raw_as5 = detail.loc[
        (detail["scenario_id"] == "AS5")
        & (detail["interval_family"] == "non_overlapping_eval_intervals")
        & (detail["model"] == "hypsometric_raw")
        & (detail["calibration_protocol"] == "fixed_constants")
    ].copy()
    if len(raw_as5):
        raw_as5["cluster_id"] = raw_as5["collection_run_id"].astype(str)
        raw_as5["absolute_error_for_ci"] = raw_as5["absolute_error_m"]
        ci = grouped_bootstrap_ci(
            raw_as5,
            group_column="cluster_id",
            value_column="absolute_error_for_ci",
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        mask = (
            (result["metrics_scope"] == "scenario")
            & (result["scenario_id"] == "AS5")
            & (result["interval_family"] == "non_overlapping_eval_intervals")
            & (result["model"] == "hypsometric_raw")
            & (result["calibration_protocol"] == "fixed_constants")
        )
        result.loc[mask, "mae_cluster_bootstrap_ci_low_m"] = ci["ci_low"]
        result.loc[mask, "mae_cluster_bootstrap_ci_high_m"] = ci["ci_high"]
        result.loc[mask, "ci_cluster_count"] = ci["n_groups"]
        result.loc[mask, "ci_resamples"] = ci["n_resamples"]
        result.loc[mask, "ci_seed"] = ci["seed"]
    return result


def calibrate_perfloc(
    detail: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    raw = detail.loc[
        (detail["model"] == "hypsometric_raw")
        & (detail["interval_family"] != "all_valid_anchor_pairs")
    ].copy()
    training_base = raw.loc[
        raw["interval_family"] == "non_overlapping_eval_intervals"
    ].copy()
    training_base["unit_id"] = (
        training_base["collection_run_id"].astype(str)
        + "::"
        + training_base["device_id"].astype(str)
    )
    raw["unit_id"] = (
        raw["collection_run_id"].astype(str) + "::" + raw["device_id"].astype(str)
    )
    calibrated: list[pd.DataFrame] = []
    parameters: list[dict[str, Any]] = []
    runs = sorted(training_base["collection_run_id"].unique())
    for held_run in runs:
        train = training_base.loc[training_base["collection_run_id"] != held_run]
        test = raw.loc[raw["collection_run_id"] == held_run]
        if not len(train) or not len(test):
            continue
        for calibration in fit_two_calibrations(train, "collection_run_id"):
            prediction = apply_frozen_to_test(
                calibration,
                test["physical_delta_m"],
                test["delta_t_s"],
                test_groups=[held_run],
            )
            frame = test.copy()
            suffix = (
                "scale_calibrated"
                if calibration.model == "scale_only"
                else "scale_drift_calibrated"
            )
            frame["model"] = f"hypsometric_{suffix}"
            frame["predicted_delta_m"] = prediction
            frame["residual_m"] = prediction - frame["reference_delta_m"]
            frame["absolute_error_m"] = np.abs(frame["residual_m"])
            frame["calibration_protocol"] = "leave_one_collection_run_out"
            frame["fold_id"] = held_run
            frame["scale_a"] = calibration.scale_a
            frame["drift_b_mps"] = calibration.drift_b_mps
            calibrated.append(frame)
            record = calibration.to_dict()
            record.update(
                {
                    "dataset": "PerfLoc",
                    "evaluation": "leave_one_collection_run_out",
                    "fold_id": held_run,
                    "test_groups": held_run,
                    "train_groups": "|".join(calibration.train_groups),
                }
            )
            parameters.append(record)
    for collection_run, run_frame in training_base.groupby("collection_run_id"):
        devices = sorted(run_frame["device_id"].unique())
        if len(devices) < 2:
            continue
        for held_device in devices:
            train = run_frame.loc[run_frame["device_id"] != held_device]
            test = raw.loc[
                (raw["collection_run_id"] == collection_run)
                & (raw["device_id"] == held_device)
            ]
            if not len(train) or not len(test):
                continue
            for calibration in fit_two_calibrations(train, "unit_id"):
                test_unit = f"{collection_run}::{held_device}"
                prediction = apply_frozen_to_test(
                    calibration,
                    test["physical_delta_m"],
                    test["delta_t_s"],
                    test_groups=[test_unit],
                )
                frame = test.copy()
                suffix = (
                    "scale_calibrated"
                    if calibration.model == "scale_only"
                    else "scale_drift_calibrated"
                )
                frame["model"] = f"hypsometric_{suffix}"
                frame["predicted_delta_m"] = prediction
                frame["residual_m"] = prediction - frame["reference_delta_m"]
                frame["absolute_error_m"] = np.abs(frame["residual_m"])
                frame["calibration_protocol"] = (
                    "paired_leave_one_device_out_within_run"
                )
                frame["fold_id"] = test_unit
                frame["scale_a"] = calibration.scale_a
                frame["drift_b_mps"] = calibration.drift_b_mps
                calibrated.append(frame)
                record = calibration.to_dict()
                record.update(
                    {
                        "dataset": "PerfLoc",
                        "evaluation": "paired_leave_one_device_out_within_run",
                        "fold_id": test_unit,
                        "test_groups": test_unit,
                        "train_groups": "|".join(calibration.train_groups),
                    }
                )
                parameters.append(record)
    return pd.concat(calibrated, ignore_index=True), parameters


def cross_dataset_results(
    advio: pd.DataFrame, perfloc: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    advio_raw = advio.loc[advio["model"] == "hypsometric_raw"].copy()
    advio_train = advio_raw.loc[
        (advio_raw["evaluation_protocol"] == "event_count")
        & (advio_raw["horizon"] == 1)
    ].copy()
    perfloc_raw = perfloc.loc[
        (perfloc["model"] == "hypsometric_raw")
        & (perfloc["interval_family"] != "all_valid_anchor_pairs")
    ].copy()
    perfloc_train = perfloc_raw.loc[
        perfloc_raw["interval_family"] == "non_overlapping_eval_intervals"
    ].copy()
    advio_train["source_group"] = "ADVIO::" + advio_train["sequence_id"].astype(str)
    perfloc_train["source_group"] = (
        "PerfLoc::"
        + perfloc_train["collection_run_id"].astype(str)
        + "::"
        + perfloc_train["device_id"].astype(str)
    )
    parameters: list[dict[str, Any]] = []
    advio_target = [advio_raw.copy()]
    perfloc_target = [perfloc_raw.copy()]
    advio_target[0]["transfer_protocol"] = "fixed_physics_no_calibration"
    perfloc_target[0]["transfer_protocol"] = "fixed_physics_no_calibration"
    for calibration in fit_two_calibrations(advio_train, "source_group"):
        test_groups = sorted(
            ("PerfLoc::" + perfloc_raw["collection_run_id"].astype(str)).unique()
        )
        prediction = apply_frozen_to_test(
            calibration,
            perfloc_raw["physical_delta_m"],
            perfloc_raw["delta_t_s"],
            test_groups=test_groups,
        )
        frame = perfloc_raw.copy()
        frame["predicted_delta_m"] = prediction
        frame["residual_m"] = prediction - frame["reference_delta_m"]
        frame["absolute_error_m"] = np.abs(frame["residual_m"])
        frame["model"] = f"advio_trained_{calibration.model}"
        frame["transfer_protocol"] = "ADVIO_train_to_PerfLoc_test"
        frame["scale_a"] = calibration.scale_a
        frame["drift_b_mps"] = calibration.drift_b_mps
        perfloc_target.append(frame)
        record = calibration.to_dict()
        record.update(
            {
                "dataset": "cross_dataset",
                "evaluation": "ADVIO_train_to_PerfLoc_test",
                "fold_id": "all_source_groups",
                "test_groups": "PerfLoc",
                "train_groups": "|".join(calibration.train_groups),
            }
        )
        parameters.append(record)
    for calibration in fit_two_calibrations(perfloc_train, "source_group"):
        test_groups = sorted(("ADVIO::" + advio_raw["sequence_id"].astype(str)).unique())
        prediction = apply_frozen_to_test(
            calibration,
            advio_raw["physical_delta_m"],
            advio_raw["delta_t_s"],
            test_groups=test_groups,
        )
        frame = advio_raw.copy()
        frame["predicted_delta_m"] = prediction
        frame["residual_m"] = prediction - frame["reference_delta_m"]
        frame["absolute_error_m"] = np.abs(frame["residual_m"])
        frame["model"] = f"perfloc_trained_{calibration.model}"
        frame["transfer_protocol"] = "PerfLoc_train_to_ADVIO_test"
        frame["scale_a"] = calibration.scale_a
        frame["drift_b_mps"] = calibration.drift_b_mps
        advio_target.append(frame)
        record = calibration.to_dict()
        record.update(
            {
                "dataset": "cross_dataset",
                "evaluation": "PerfLoc_train_to_ADVIO_test",
                "fold_id": "all_source_groups",
                "test_groups": "ADVIO",
                "train_groups": "|".join(calibration.train_groups),
            }
        )
        parameters.append(record)
    return (
        pd.concat(advio_target, ignore_index=True),
        pd.concat(perfloc_target, ignore_index=True),
        parameters,
    )


def cross_metrics(advio: pd.DataFrame, perfloc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for values, frame in advio.groupby(
        ["transfer_protocol", "model", "evaluation_protocol", "horizon", "sequence_id"],
        dropna=False,
    ):
        keys = [
            "transfer_protocol",
            "model",
            "evaluation_protocol",
            "horizon",
            "sequence_id",
        ]
        row = dict(zip(keys, values, strict=True))
        row.update(metric_record(frame))
        row.update(
            {
                "target_dataset": "ADVIO",
                "scenario_id": "not_provided",
                "statistical_unit": "complete_sequence",
            }
        )
        rows.append(row)
    for values, frame in perfloc.groupby(
        [
            "transfer_protocol",
            "model",
            "interval_family",
            "scenario_id",
            "collection_run_id",
            "device_id",
        ],
        dropna=False,
    ):
        keys = [
            "transfer_protocol",
            "model",
            "interval_family",
            "scenario_id",
            "collection_run_id",
            "device_id",
        ]
        row = dict(zip(keys, values, strict=True))
        row.update(metric_record(frame))
        row.update(
            {
                "target_dataset": "PerfLoc",
                "statistical_unit": "collection_run_device",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def residual_analysis(advio: pd.DataFrame, perfloc: pd.DataFrame) -> pd.DataFrame:
    a = advio.loc[
        (advio["model"] == "hypsometric_raw")
        & (advio["evaluation_protocol"] == "event_count")
        & (advio["horizon"] == 1)
        & (advio["calibration_protocol"] == "fixed_constants")
    ].copy()
    p = perfloc.loc[
        (perfloc["model"] == "hypsometric_raw")
        & (perfloc["interval_family"] == "non_overlapping_eval_intervals")
        & (perfloc["calibration_protocol"] == "fixed_constants")
    ].copy()
    frame = pd.concat([a, p], ignore_index=True)
    rows: list[dict[str, Any]] = []
    numeric = [
        "pressure_delta_pa",
        "delta_t_s",
        "vertical_displacement_abs_m",
        "pressure_sampling_rate_hz",
        "pressure_dt_jitter_s",
        "absolute_pressure_pa",
        "sequence_elapsed_time_s",
        "imu_acc_mag_mean_mps2",
        "imu_acc_mag_std_mps2",
    ]
    for dataset, group in frame.groupby("dataset_id"):
        for variable in numeric:
            clean = group[[variable, "residual_m", "absolute_error_m"]].dropna()
            correlation = (
                clean[variable].corr(clean["residual_m"])
                if len(clean) >= 3 and clean[variable].std() > 0
                else np.nan
            )
            absolute_correlation = (
                clean[variable].corr(clean["absolute_error_m"])
                if len(clean) >= 3 and clean[variable].std() > 0
                else np.nan
            )
            rows.append(
                {
                    "analysis_type": "numeric_correlation",
                    "dataset_id": dataset,
                    "scenario_id": "all",
                    "variable": variable,
                    "group_value": "all",
                    "n_observations": len(clean),
                    "pearson_r_with_residual": correlation,
                    "pearson_r_with_absolute_error": absolute_correlation,
                    "mean_residual_m": group["residual_m"].mean(),
                    "mae_m": group["absolute_error_m"].mean(),
                }
            )
    categorical = [
        "device_id",
        "dataset_id",
        "scenario_id",
        "collection_run_id",
        "contains_pressure_anomaly",
    ]
    for variable in categorical:
        for value, group in frame.groupby(variable, dropna=False):
            rows.append(
                {
                    "analysis_type": "group_summary",
                    "dataset_id": (
                        group["dataset_id"].iloc[0]
                        if group["dataset_id"].nunique() == 1
                        else "combined"
                    ),
                    "scenario_id": (
                        group["scenario_id"].iloc[0]
                        if group["scenario_id"].nunique() == 1
                        else "all"
                    ),
                    "variable": variable,
                    "group_value": str(value),
                    "n_observations": len(group),
                    "pearson_r_with_residual": np.nan,
                    "mean_residual_m": group["residual_m"].mean(),
                    "mae_m": group["absolute_error_m"].mean(),
                }
            )
    return pd.DataFrame(rows)


def make_figures(
    figure_root: Path,
    advio: pd.DataFrame,
    perfloc: pd.DataFrame,
    eligibility: pd.DataFrame,
) -> None:
    figure_root.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    raw_acc = advio.loc[
        (advio["model"] == "hypsometric_raw")
        & (advio["evaluation_protocol"] == "accumulated_sequence")
        & (advio["calibration_protocol"] == "fixed_constants")
    ]
    top = (
        eligibility.loc[eligibility["dataset_id"] == "ADVIO"]
        .nlargest(4, "reference_z_range_m")["sequence_id"]
        .tolist()
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    for axis, sequence in zip(axes.flat, top, strict=False):
        frame = raw_acc.loc[raw_acc["sequence_id"] == sequence].sort_values(
            "end_timestamp_s"
        )
        axis.plot(
            frame["end_timestamp_s"],
            frame["reference_delta_m"],
            label="canonical reference",
            linewidth=2,
        )
        axis.plot(
            frame["end_timestamp_s"],
            frame["predicted_delta_m"],
            label="fixed log-pressure",
            linewidth=1.5,
        )
        axis.set_title(sequence)
        axis.set_xlabel("local sequence time (s)")
        axis.set_ylabel("relative height (m, +up)")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(figure_root / "advio_representative_accumulated_height.png", dpi=160)
    plt.close(fig)

    core_pf = perfloc.loc[
        (perfloc["model"] == "hypsometric_raw")
        & (perfloc["interval_family"] == "non_overlapping_eval_intervals")
        & (perfloc["calibration_protocol"] == "fixed_constants")
    ]
    fig, axis = plt.subplots(figsize=(7, 6))
    for scenario, group in core_pf.groupby("scenario_id"):
        axis.scatter(
            group["reference_delta_m"],
            group["predicted_delta_m"],
            s=24,
            alpha=0.65,
            label=scenario,
        )
    limits = [
        min(core_pf["reference_delta_m"].min(), core_pf["predicted_delta_m"].min()),
        max(core_pf["reference_delta_m"].max(), core_pf["predicted_delta_m"].max()),
    ]
    axis.plot(limits, limits, "k--", label="identity")
    axis.set_xlabel("anchor height change (m)")
    axis.set_ylabel("physical height change (m)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_root / "perfloc_nonoverlap_prediction_vs_reference.png", dpi=160)
    plt.close(fig)

    residual_frame = pd.concat(
        [
            advio.loc[
                (advio["model"] == "hypsometric_raw")
                & (advio["evaluation_protocol"] == "event_count")
                & (advio["horizon"] == 1)
                & (advio["calibration_protocol"] == "fixed_constants")
            ],
            core_pf,
        ],
        ignore_index=True,
    )
    plots = [
        ("sequence_elapsed_time_s", "residual_vs_time.png", "elapsed time (s)"),
        ("physical_delta_m", "residual_vs_physical_height.png", "physical delta h (m)"),
        ("delta_t_s", "residual_vs_duration.png", "interval duration (s)"),
    ]
    for column, filename, xlabel in plots:
        fig, axis = plt.subplots(figsize=(7, 5))
        for dataset, group in residual_frame.groupby("dataset_id"):
            sampled = group.iloc[:: max(1, len(group) // 5000)]
            axis.scatter(
                sampled[column], sampled["residual_m"], s=8, alpha=0.35, label=dataset
            )
        axis.axhline(0, color="black", linewidth=1)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("physical residual (m)")
        axis.legend()
        fig.tight_layout()
        fig.savefig(figure_root / filename, dpi=160)
        plt.close(fig)

    for variable, filename in [
        ("device_id", "residual_by_device.png"),
        ("dataset_id", "residual_by_dataset.png"),
        ("scenario_id", "residual_by_scenario.png"),
    ]:
        groups = [
            (str(name), group["residual_m"].to_numpy(float))
            for name, group in residual_frame.groupby(variable)
        ]
        fig, axis = plt.subplots(figsize=(max(7, len(groups) * 1.25), 5))
        axis.boxplot([values for _, values in groups], showfliers=False)
        axis.set_xticklabels([name for name, _ in groups], rotation=25, ha="right")
        axis.set_ylabel("physical residual (m)")
        fig.tight_layout()
        fig.savefig(figure_root / filename, dpi=160)
        plt.close(fig)

    h1 = advio.loc[
        (advio["model"] == "hypsometric_raw")
        & (advio["evaluation_protocol"] == "event_count")
        & (advio["horizon"] == 1)
        & (advio["calibration_protocol"] == "fixed_constants")
    ]
    fig, axis = plt.subplots(figsize=(9, 6))
    for sequence, group in h1.groupby("sequence_id"):
        ordered = group.sort_values("end_timestamp_s")
        axis.plot(
            ordered["end_timestamp_s"],
            ordered["residual_m"].cumsum(),
            alpha=0.55,
            linewidth=1,
            label=sequence if sequence in top else None,
        )
    axis.set_xlabel("local sequence time (s)")
    axis.set_ylabel("cumulative adjacent-event residual (m)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_root / "advio_cumulative_drift_curves.png", dpi=160)
    plt.close(fig)


def diagnostic_global_parameters(
    advio: pd.DataFrame, perfloc: pd.DataFrame
) -> list[dict[str, Any]]:
    frames = {
        "ADVIO": advio.loc[
            (advio["model"] == "hypsometric_raw")
            & (advio["evaluation_protocol"] == "event_count")
            & (advio["horizon"] == 1)
        ].assign(fit_group=lambda x: x["sequence_id"]),
        "PerfLoc": perfloc.loc[
            (perfloc["model"] == "hypsometric_raw")
            & (perfloc["interval_family"] == "non_overlapping_eval_intervals")
        ].assign(
            fit_group=lambda x: x["collection_run_id"].astype(str)
            + "::"
            + x["device_id"].astype(str)
        ),
    }
    rows = []
    for dataset, frame in frames.items():
        for fit in fit_two_calibrations(frame, "fit_group"):
            record = fit.to_dict()
            record.update(
                {
                    "dataset": dataset,
                    "evaluation": "all_data_diagnostic_parameter_comparison_only",
                    "fold_id": "not_a_test_result",
                    "test_groups": "",
                    "train_groups": "|".join(fit.train_groups),
                }
            )
            rows.append(record)
    return rows


def main() -> int:
    args = parse_args()
    paths = load_machine_paths()
    processed_root = (args.processed_root or Path(paths["processed_root"])).resolve()
    output_root = (args.output_root or Path(paths["output_root"])).resolve()
    metrics_root = output_root / "metrics"
    audit_root = output_root / "audits"
    report_root = output_root / "reports"
    figure_root = output_root / "figures" / "physics_baselines"
    for path in (metrics_root, audit_root, report_root, figure_root):
        path.mkdir(parents=True, exist_ok=True)

    before = tree_signature(processed_root)
    advio_fixed, advio_eligibility, _ = load_advio(processed_root)
    perfloc_fixed, perfloc_eligibility = load_perfloc(processed_root)
    advio_calibrated, advio_parameters, assignments = calibrate_advio(advio_fixed)
    perfloc_calibrated, perfloc_parameters = calibrate_perfloc(perfloc_fixed)
    advio_all = pd.concat([advio_fixed, advio_calibrated], ignore_index=True)
    perfloc_all = pd.concat([perfloc_fixed, perfloc_calibrated], ignore_index=True)

    anomaly_sensitivity = perfloc_fixed.loc[
        (perfloc_fixed["device_id"] == "motorola_Nexus_6_google")
        & (~perfloc_fixed["contains_pressure_anomaly"])
        & (perfloc_fixed["model"] == "hypsometric_raw")
        & (perfloc_fixed["interval_family"] != "all_valid_anchor_pairs")
    ].copy()
    anomaly_sensitivity["model"] = "hypsometric_raw_anomaly_excluded_sensitivity"
    anomaly_sensitivity["calibration_protocol"] = "sensitivity_only"
    perfloc_metric_input = pd.concat(
        [perfloc_all, anomaly_sensitivity], ignore_index=True
    )

    advio_metric_table = advio_metrics(advio_all)
    perfloc_metric_table = perfloc_metrics(perfloc_metric_input)
    cross_advio, cross_perfloc, cross_parameters = cross_dataset_results(
        advio_fixed, perfloc_fixed
    )
    cross_metric_table = cross_metrics(cross_advio, cross_perfloc)
    residual_table = residual_analysis(advio_fixed, perfloc_fixed)
    eligibility = pd.concat(
        [advio_eligibility, perfloc_eligibility], ignore_index=True
    )
    parameter_table = pd.DataFrame(
        advio_parameters
        + perfloc_parameters
        + cross_parameters
        + diagnostic_global_parameters(advio_fixed, perfloc_fixed)
    )

    advio_metric_table.to_csv(
        metrics_root / "physics_baselines_advio.csv", index=False
    )
    perfloc_metric_table.to_csv(
        metrics_root / "physics_baselines_perfloc.csv", index=False
    )
    cross_metric_table.to_csv(
        metrics_root / "physics_cross_dataset.csv", index=False
    )
    residual_table.to_csv(
        metrics_root / "physics_residual_analysis.csv", index=False
    )
    parameter_table.to_csv(
        audit_root / "phase4_calibration_parameters.csv", index=False
    )
    eligibility.to_csv(audit_root / "phase4_data_eligibility.csv", index=False)

    detail_columns = [
        "dataset_id",
        "sequence_id",
        "scenario_id",
        "collection_run_id",
        "device_id",
        "interval_family",
        "evaluation_protocol",
        "horizon",
        "start_index",
        "end_index",
        "start_timestamp_s",
        "end_timestamp_s",
        "delta_t_s",
        "pressure_start_pa",
        "pressure_end_pa",
        "pressure_delta_pa",
        "physical_delta_m",
        "reference_delta_m",
        "predicted_delta_m",
        "residual_m",
        "absolute_error_m",
        "contains_pressure_anomaly",
        "pressure_sample_count",
        "pressure_sampling_rate_hz",
        "pressure_dt_jitter_s",
        "imu_acc_mag_mean_mps2",
        "imu_acc_mag_std_mps2",
        "model",
        "calibration_protocol",
        "fold_id",
        "independent_test_sample",
    ]
    pd.concat(
        [
            advio_all.loc[:, detail_columns],
            perfloc_all.loc[:, detail_columns],
        ],
        ignore_index=True,
    ).to_parquet(
        metrics_root / "physics_interval_details.parquet",
        index=False,
        compression="zstd",
    )

    split_manifest = {
        "status": "provisional_phase4_not_frozen_for_phase5",
        "advio": {
            "method": "GroupKFold",
            "n_splits": 5,
            "group": "complete_sequence_id",
            "fold_assignment": assignments,
        },
        "perfloc": {
            "leave_one_collection_run_out": True,
            "paired_leave_one_device_out_within_run": True,
            "interval_random_split": False,
            "all_pairs_independent": False,
        },
    }
    (audit_root / "phase4_provisional_groups.yaml").write_text(
        yaml.safe_dump(split_manifest, sort_keys=True)
    )

    make_figures(figure_root, advio_fixed, perfloc_fixed, eligibility)
    after = tree_signature(processed_root)
    integrity = {
        "before": {key: before[key] for key in before if key != "files"},
        "after": {key: after[key] for key in after if key != "files"},
        "identical": before["tree_sha256"] == after["tree_sha256"],
    }
    (audit_root / "phase4_processed_integrity.json").write_text(
        json.dumps(integrity, indent=2)
    )
    if not integrity["identical"]:
        raise RuntimeError("processed input tree changed during Phase 4")

    summary = {
        "phase": 4,
        "physics_runs": 1,
        "bootstrap_seed_count": 1,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "git_commit_at_run_start": git_commit(),
        "processed_tree_sha256": before["tree_sha256"],
        "processed_file_count": before["file_count"],
        "processed_total_bytes": before["total_bytes"],
        "advio_sequence_count": int(
            (eligibility["dataset_id"] == "ADVIO").sum()
        ),
        "advio_main_eligible_count": int(
            (
                (eligibility["dataset_id"] == "ADVIO")
                & eligibility["height_baseline_main_eligible"]
            ).sum()
        ),
        "perfloc_sequence_count": int(
            (eligibility["dataset_id"] == "PerfLoc").sum()
        ),
        "perfloc_barometer_sequence_count": int(
            (
                (eligibility["dataset_id"] == "PerfLoc")
                & eligibility["has_barometer"]
            ).sum()
        ),
        "oneplus_excluded_count": int(
            (
                (eligibility["dataset_id"] == "PerfLoc")
                & ~eligibility["has_barometer"]
            ).sum()
        ),
        "nexus_raw_anomaly_count": int(
            eligibility.get("pressure_anomaly_count", pd.Series(dtype=float))
            .fillna(0)
            .sum()
        ),
        "advio_detail_rows": len(advio_all),
        "perfloc_detail_rows": len(perfloc_all),
        "all_pairs_detail_rows": int(
            (
                (perfloc_fixed["interval_family"] == "all_valid_anchor_pairs")
                & (perfloc_fixed["model"] == "hypsometric_raw")
            ).sum()
        ),
        "all_pairs_used_as_independent": False,
        "candidate_annotations_used": False,
        "processed_unchanged": True,
        "output_files": {
            "advio_metrics": str(metrics_root / "physics_baselines_advio.csv"),
            "perfloc_metrics": str(metrics_root / "physics_baselines_perfloc.csv"),
            "cross_dataset": str(metrics_root / "physics_cross_dataset.csv"),
            "residual_analysis": str(metrics_root / "physics_residual_analysis.csv"),
        },
    }
    (report_root / "phase4_run_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
