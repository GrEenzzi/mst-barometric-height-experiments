"""Explicit window, sequence, run, and seed aggregation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def error_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, float)
    reference = np.asarray(reference, float)
    if prediction.shape != reference.shape or prediction.ndim != 1 or not len(prediction):
        raise ValueError("equal nonempty vectors required")
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise ValueError("metrics refuse nonfinite values")
    error = prediction - reference
    return {
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(np.square(error)))),
        "bias_m": float(np.mean(error)),
    }


def unit_macro_metrics(
    frame: pd.DataFrame,
    *,
    unit: str,
    prediction: str = "prediction_m",
    reference: str = "reference_m",
) -> tuple[pd.DataFrame, dict[str, float]]:
    required = {unit, prediction, reference}
    if required - set(frame):
        raise ValueError("aggregation frame is incomplete")
    rows = []
    for value, group in frame.groupby(unit, sort=True):
        rows.append({unit: value, **error_metrics(group[prediction], group[reference])})
    per_unit = pd.DataFrame(rows)
    macro = {
        "unit_count": int(len(per_unit)),
        "macro_mae_m": float(per_unit["mae_m"].mean()),
        "macro_rmse_m": float(per_unit["rmse_m"].mean()),
        "pooled_mae_m": error_metrics(frame[prediction], frame[reference])["mae_m"],
        "pooled_rmse_m": error_metrics(frame[prediction], frame[reference])["rmse_m"],
    }
    return per_unit, macro


def seed_summary(values: np.ndarray | list[float]) -> dict[str, float | int]:
    array = np.asarray(values, float)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("finite seed vector required")
    return {
        "seed_count": int(len(array)),
        "mean": float(array.mean()),
        "population_sd_ddof0": float(array.std(ddof=0)),
        "sample_sd_ddof1": float(array.std(ddof=1)) if len(array) > 1 else float("nan"),
        "median": float(np.median(array)),
        "worst": float(np.max(array)),
        "best": float(np.min(array)),
    }

