"""Height-change metrics with explicit duration and displacement denominators."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def height_change_metrics(
    prediction_m: ArrayLike,
    reference_m: ArrayLike,
    *,
    duration_s: ArrayLike | None = None,
    endpoint_net_error_m: float | None = None,
    nonzero_threshold_m: float = 1e-6,
) -> dict[str, float | int]:
    """Compute the Phase-4 metric set on one declared statistical unit."""

    prediction = np.asarray(prediction_m, dtype=np.float64)
    reference = np.asarray(reference_m, dtype=np.float64)
    if prediction.ndim != 1 or prediction.shape != reference.shape:
        raise ValueError("prediction and reference must be equal-length vectors")
    duration = (
        np.full_like(prediction, np.nan)
        if duration_s is None
        else np.asarray(duration_s, dtype=np.float64)
    )
    if duration.shape != prediction.shape:
        raise ValueError("duration_s shape must match observations")
    valid = np.isfinite(prediction) & np.isfinite(reference)
    if not np.any(valid):
        raise ValueError("no finite prediction/reference pairs")
    prediction = prediction[valid]
    reference = reference[valid]
    duration = duration[valid]
    residual = prediction - reference
    absolute = np.abs(residual)
    vertical_denominator = float(np.sum(np.abs(reference)))
    duration_minutes = float(np.nansum(duration) / 60.0)
    nonzero = np.abs(reference) > nonzero_threshold_m
    direction_accuracy = (
        float(np.mean(np.sign(prediction[nonzero]) == np.sign(reference[nonzero])))
        if np.count_nonzero(nonzero)
        else float("nan")
    )
    correlation = (
        float(np.corrcoef(prediction, reference)[0, 1])
        if len(prediction) >= 2
        and np.std(prediction) > 0
        and np.std(reference) > 0
        else float("nan")
    )
    if endpoint_net_error_m is None:
        endpoint_net_error_m = float(residual[-1])
    return {
        "n_observations": int(len(prediction)),
        "mae_m": float(np.mean(absolute)),
        "rmse_m": float(np.sqrt(np.mean(residual**2))),
        "median_absolute_error_m": float(np.median(absolute)),
        "p90_absolute_error_m": float(np.percentile(absolute, 90)),
        "p95_absolute_error_m": float(np.percentile(absolute, 95)),
        "signed_bias_m": float(np.mean(residual)),
        "endpoint_net_height_error_m": float(endpoint_net_error_m),
        "endpoint_net_height_absolute_error_m": float(abs(endpoint_net_error_m)),
        "error_per_meter": (
            float(np.sum(absolute) / vertical_denominator)
            if vertical_denominator > 0
            else float("nan")
        ),
        "absolute_error_per_minute_m": (
            float(np.sum(absolute) / duration_minutes)
            if duration_minutes > 0
            else float("nan")
        ),
        "direction_accuracy": direction_accuracy,
        "correlation": correlation,
        "reference_abs_sum_m": vertical_denominator,
        "duration_sum_s": float(np.nansum(duration)),
    }


def residuals(prediction_m: ArrayLike, reference_m: ArrayLike) -> np.ndarray:
    prediction = np.asarray(prediction_m, dtype=np.float64)
    reference = np.asarray(reference_m, dtype=np.float64)
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference shapes differ")
    return prediction - reference
