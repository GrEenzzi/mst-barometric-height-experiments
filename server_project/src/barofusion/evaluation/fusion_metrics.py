"""Sequence-level and native-event metrics for ADVIO height fusion."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _arrays(*items: ArrayLike) -> list[np.ndarray]:
    values = [np.asarray(item, dtype=float).reshape(-1) for item in items]
    if not values or not len(values[0]) or any(len(value) != len(values[0]) for value in values):
        raise ValueError("matching, nonempty metric arrays required")
    if any(np.any(~np.isfinite(value)) for value in values):
        raise ValueError("finite metric arrays required")
    return values


def _relative_error_by_event(predicted: np.ndarray, reference: np.ndarray, horizon: int) -> np.ndarray:
    if horizon <= 0 or len(predicted) <= horizon:
        return np.empty(0)
    return (predicted[horizon:] - predicted[:-horizon]) - (reference[horizon:] - reference[:-horizon])


def _relative_error_by_time(
    timestamp: np.ndarray, predicted: np.ndarray, reference: np.ndarray, duration_s: float
) -> np.ndarray:
    errors = []
    for start in range(len(timestamp) - 1):
        end = int(np.searchsorted(timestamp, timestamp[start] + duration_s, side="left"))
        if end >= len(timestamp):
            continue
        errors.append((predicted[end] - predicted[start]) - (reference[end] - reference[start]))
    return np.asarray(errors, dtype=float)


def fusion_metric_row(
    timestamp_s: ArrayLike,
    predicted_height_m: ArrayLike,
    reference_height_m: ArrayLike,
) -> dict[str, float | int]:
    """Evaluate relative to the first node; this alignment is evaluation-only."""

    timestamp, predicted, reference = _arrays(timestamp_s, predicted_height_m, reference_height_m)
    if np.any(np.diff(timestamp) <= 0):
        raise ValueError("strictly increasing event timestamps required")
    predicted_relative = predicted - predicted[0]
    reference_relative = reference - reference[0]
    error = predicted_relative - reference_relative
    increment_error = np.diff(predicted_relative) - np.diff(reference_relative)
    result: dict[str, float | int] = {
        "event_count": int(len(timestamp)),
        "vertical_ate_m": float(np.mean(np.abs(error))),
        "vertical_rmse_m": float(np.sqrt(np.mean(np.square(error)))),
        "endpoint_height_error_m": float(abs(error[-1])),
        "endpoint_signed_error_m": float(error[-1]),
        "maximum_absolute_height_error_m": float(np.max(np.abs(error))),
        "accumulated_vertical_drift_m": float(np.sum(np.abs(increment_error))),
        "micro_event_mae_m": float(np.mean(np.abs(increment_error))),
        "micro_event_rmse_m": float(np.sqrt(np.mean(np.square(increment_error)))),
    }
    for horizon in (1, 2, 4, 8):
        relative = _relative_error_by_event(predicted_relative, reference_relative, horizon)
        result[f"h{horizon}_count"] = int(len(relative))
        result[f"h{horizon}_rmse_m"] = float(np.sqrt(np.mean(np.square(relative)))) if len(relative) else float("nan")
    for duration in (2, 4, 8, 16):
        relative = _relative_error_by_time(timestamp, predicted_relative, reference_relative, float(duration))
        result[f"tau{duration}_count"] = int(len(relative))
        result[f"tau{duration}_rmse_m"] = float(np.sqrt(np.mean(np.square(relative)))) if len(relative) else float("nan")
    return result
