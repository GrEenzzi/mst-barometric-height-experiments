"""Leakage guards and deterministic aggregation for Phase 8 zero-shot tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from barofusion.evaluation.uncertainty_metrics import uncertainty_metric_row
from barofusion.preprocessing.normalization import NormalizerState


NEGATIVE_TRANSFER_RELATIVE_THRESHOLD = 0.10
SOURCE_FOLD_ENSEMBLE_LABEL = "source_fold_ensemble"
FORBIDDEN_TARGET_COLUMNS = frozenset(
    {
        "delta_height_m",
        "start_elevation_m",
        "end_elevation_m",
        "start_z_m",
        "end_z_m",
        "reference_delta_height_m",
        "residual_sum_target_m",
        "target_residual_m",
    }
)


def interval_id(row: Mapping[str, object] | pd.Series) -> str:
    """Stable identity independent of whether an interval is duplicated by type."""

    payload = "|".join(
        str(row[key])
        for key in (
            "dataset_id",
            "sequence_id",
            "collection_run_id",
            "device_id",
            "start_anchor_index",
            "end_anchor_index",
        )
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def assert_target_blind_frame(frame: pd.DataFrame) -> None:
    leaked = FORBIDDEN_TARGET_COLUMNS & set(frame.columns)
    if leaked:
        raise ValueError(f"target-blind frame contains target columns: {sorted(leaked)}")


def assert_zero_shot_provenance(
    *,
    normalizer: NormalizerState,
    target_group_ids: Iterable[str],
    variance_fit_split_role: str,
) -> None:
    """Reject target-domain fitting and non-validation variance calibration."""

    target = set(map(str, target_group_ids))
    overlap = target & set(normalizer.train_groups)
    if overlap:
        raise ValueError(f"PerfLoc groups entered normalizer fit: {sorted(overlap)}")
    if variance_fit_split_role != "validation":
        raise ValueError("variance calibration must be ADVIO validation-only")


def choose_nearest_horizon_bin(
    value: float, bins: Iterable[float]
) -> float:
    """Frozen nearest-bin rule; ties resolve to the smaller source bin."""

    candidates = sorted(float(item) for item in bins)
    if not candidates or not np.isfinite(value) or value <= 0:
        raise ValueError("positive value and at least one horizon bin required")
    return min(candidates, key=lambda item: (abs(item - value), item))


def aggregate_anchor_intervals(
    intervals: pd.DataFrame,
    event_predictions: pd.DataFrame,
    *,
    prediction_column: str,
    variance_column: str | None = None,
) -> pd.DataFrame:
    """Aggregate native event increments over frozen (start, end] indexes.

    The function intentionally accepts no interpolation inputs and verifies
    sequence/run/device identity before summing.
    """

    required = {
        "sequence_id",
        "collection_run_id",
        "device_id",
        "start_barometer_event_index",
        "end_barometer_event_index",
        "start_timestamp_s",
        "end_timestamp_s",
    }
    missing = required - set(intervals.columns)
    if missing:
        raise KeyError(f"interval columns missing: {sorted(missing)}")
    if prediction_column not in event_predictions:
        raise KeyError(prediction_column)
    rows: list[dict[str, object]] = []
    grouped: dict[str, dict[str, object]] = {}
    for sequence, group in event_predictions.groupby("sequence_id"):
        group = group.sort_values("baro_event_index")
        size = int(group["baro_event_index"].max()) + 1
        index = group["baro_event_index"].to_numpy(int)
        arrays: dict[str, np.ndarray] = {}
        for column, default in (
            (prediction_column, np.nan),
            ("physical_delta_height_m", np.nan),
            ("timestamp_s", np.nan),
            ("previous_event_timestamp_s", np.nan),
            ("pressure_anomaly_flag", 0.0),
            ("has_complete_imu_interval", 0.0),
            ("imu_acc_magnitude_mean", np.nan),
            ("imu_gyro_magnitude_mean", np.nan),
        ):
            values = np.full(size, default, dtype=float)
            values[index] = pd.to_numeric(group[column], errors="coerce").to_numpy(float)
            arrays[column] = values
        if variance_column is not None:
            values = np.full(size, np.nan, dtype=float)
            values[index] = pd.to_numeric(
                group[variance_column], errors="coerce"
            ).to_numpy(float)
            arrays[variance_column] = values
        grouped[str(sequence)] = {
            "collection_run_id": str(group["collection_run_id"].iloc[0]),
            "device_id": str(group["device_id"].iloc[0]),
            "arrays": arrays,
        }
    for interval in intervals.to_dict("records"):
        sequence = str(interval["sequence_id"])
        if sequence not in grouped:
            continue
        packed = grouped[sequence]
        if (
            packed["collection_run_id"] != str(interval["collection_run_id"])
            or packed["device_id"] != str(interval["device_id"])
        ):
            raise ValueError("cross collection-run/device aggregation attempted")
        arrays = packed["arrays"]
        start = int(interval["start_barometer_event_index"])
        end = int(interval["end_barometer_event_index"])
        if start < 0 or end <= start or end >= len(arrays[prediction_column]):
            continue
        selected = slice(start + 1, end + 1)
        prediction_values = arrays[prediction_column][selected]
        complete = bool(
            len(prediction_values) and np.isfinite(prediction_values).all()
        )
        if not complete:
            continue
        record = dict(interval)
        record["interval_id"] = interval_id(interval)
        record["event_count"] = int(end - start)
        record["physical_height_sum_m"] = float(
            arrays["physical_delta_height_m"][selected].sum()
        )
        record["residual_mean_sum_m"] = float(prediction_values.sum())
        record["predicted_delta_height_m"] = float(
            record["physical_height_sum_m"] + record["residual_mean_sum_m"]
        )
        record["event_start_timestamp_s"] = float(
            arrays["previous_event_timestamp_s"][start + 1]
        )
        record["event_end_timestamp_s"] = float(arrays["timestamp_s"][end])
        record["pressure_start_boundary_gap_s"] = float(
            record["event_start_timestamp_s"] - float(interval["start_timestamp_s"])
        )
        record["pressure_end_boundary_gap_s"] = float(
            float(interval["end_timestamp_s"]) - record["event_end_timestamp_s"]
        )
        record["pressure_boundary_gap_abs_max_s"] = max(
            abs(record["pressure_start_boundary_gap_s"]),
            abs(record["pressure_end_boundary_gap_s"]),
        )
        record["contains_pressure_anomaly"] = bool(
            np.any(arrays["pressure_anomaly_flag"][selected].astype(bool))
        )
        record["complete_event_imu_fraction"] = float(
            np.mean(arrays["has_complete_imu_interval"][selected].astype(bool))
        )
        record["imu_acc_magnitude_mean"] = float(
            np.nanmean(arrays["imu_acc_magnitude_mean"][selected])
        )
        record["imu_gyro_magnitude_mean"] = float(
            np.nanmean(arrays["imu_gyro_magnitude_mean"][selected])
        )
        if variance_column is not None:
            variance_values = arrays[variance_column][selected]
            if not np.isfinite(variance_values).all():
                continue
            record["interval_variance_m2"] = float(variance_values.sum())
        rows.append(record)
    return pd.DataFrame(rows)


def target_blind_shift_rows(
    source: pd.DataFrame,
    target_blind: pd.DataFrame,
    *,
    fold_id: str,
    feature_columns: Iterable[str],
) -> list[dict[str, object]]:
    """Compare ranges without accepting a target label column."""

    assert_target_blind_frame(target_blind)
    rows: list[dict[str, object]] = []
    for feature in feature_columns:
        source_values = pd.to_numeric(source[feature], errors="coerce").to_numpy(float)
        target_values = pd.to_numeric(target_blind[feature], errors="coerce").to_numpy(float)
        source_values = source_values[np.isfinite(source_values)]
        target_values = target_values[np.isfinite(target_values)]
        if not len(source_values) or not len(target_values):
            continue
        lower, upper = float(source_values.min()), float(source_values.max())
        rows.append(
            {
                "fold": fold_id,
                "feature": feature,
                "source_count": int(len(source_values)),
                "target_count": int(len(target_values)),
                "source_min": lower,
                "source_max": upper,
                "source_mean": float(source_values.mean()),
                "source_std": float(source_values.std()),
                "target_min": float(target_values.min()),
                "target_max": float(target_values.max()),
                "target_mean": float(target_values.mean()),
                "target_std": float(target_values.std()),
                "target_outside_source_range_fraction": float(
                    np.mean((target_values < lower) | (target_values > upper))
                ),
                "target_abs_normalized_value_gt3_fraction": (
                    float(np.mean(np.abs(target_values) > 3.0))
                    if str(feature).startswith("model_feature::")
                    else np.nan
                ),
                "target_nan_inf_count": int(len(target_blind) - len(target_values)),
                "target_labels_read": False,
            }
        )
    return rows


def mean_metric_row(
    reference_m: ArrayLike,
    predicted_m: ArrayLike,
    *,
    direction_threshold_m: float = 0.25,
    catastrophic_threshold_m: float = 2.0,
) -> dict[str, float | int]:
    reference = np.asarray(reference_m, dtype=float)
    predicted = np.asarray(predicted_m, dtype=float)
    valid = np.isfinite(reference) & np.isfinite(predicted)
    reference, predicted = reference[valid], predicted[valid]
    if not len(reference):
        raise ValueError("no finite zero-shot observations")
    error = predicted - reference
    nonzero = np.abs(reference) >= float(direction_threshold_m)
    correlation = (
        float(np.corrcoef(reference, predicted)[0, 1])
        if len(reference) > 1
        and np.std(reference) > 0
        and np.std(predicted) > 0
        else float("nan")
    )
    return {
        "sample_count": int(len(error)),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(np.square(error)))),
        "median_absolute_error_m": float(np.median(np.abs(error))),
        "p90_absolute_error_m": float(np.quantile(np.abs(error), 0.90)),
        "p95_absolute_error_m": float(np.quantile(np.abs(error), 0.95)),
        "signed_bias_m": float(np.mean(error)),
        "direction_sample_count": int(nonzero.sum()),
        "direction_accuracy": (
            float(np.mean(np.sign(predicted[nonzero]) == np.sign(reference[nonzero])))
            if nonzero.any()
            else float("nan")
        ),
        "relative_error_per_meter": float(
            np.sum(np.abs(error)) / max(np.sum(np.abs(reference)), 1e-12)
        ),
        "correlation": correlation,
        "catastrophic_error_rate": float(
            np.mean(np.abs(error) >= float(catastrophic_threshold_m))
        ),
    }


def uncertainty_row(
    reference_m: ArrayLike,
    predicted_m: ArrayLike,
    variance_m2: ArrayLike,
    *,
    high_error_threshold_m: float,
) -> dict[str, float | int]:
    error = np.asarray(predicted_m, float) - np.asarray(reference_m, float)
    return uncertainty_metric_row(
        error,
        variance_m2,
        high_error_threshold_m=high_error_threshold_m,
    )


def negative_transfer(
    learned_mae_m: float,
    fixed_physics_mae_m: float,
    *,
    threshold: float = NEGATIVE_TRANSFER_RELATIVE_THRESHOLD,
) -> tuple[bool, float]:
    if not np.isclose(threshold, NEGATIVE_TRANSFER_RELATIVE_THRESHOLD):
        raise ValueError("Phase 8 negative-transfer threshold is frozen at 10%")
    degradation = (float(learned_mae_m) - float(fixed_physics_mae_m)) / max(
        float(fixed_physics_mae_m), 1e-12
    )
    return bool(degradation > threshold), float(degradation)


def write_target_blind_gate(
    path: str | Path, *, config_hash: str, audit_sha256: str
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "target_labels_read": False,
                "target_blind_audit_complete": True,
                "config_hash": config_hash,
                "audit_sha256": audit_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )


def verify_target_blind_gate(
    path: str | Path, *, config_hash: str, audit_sha256: str
) -> None:
    payload = json.loads(Path(path).read_text())
    expected = {
        "target_labels_read": False,
        "target_blind_audit_complete": True,
        "config_hash": config_hash,
        "audit_sha256": audit_sha256,
    }
    if payload != expected:
        raise RuntimeError("target-blind gate does not match frozen audit/config")
