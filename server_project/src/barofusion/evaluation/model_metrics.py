"""Sequence-first metrics and diagnostics for Phase 6 residual models."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _basic_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    meaningful_threshold_m: float = 0.05,
) -> dict[str, float | int]:
    error = prediction - reference
    absolute = np.abs(error)
    meaningful = np.abs(reference) >= meaningful_threshold_m
    return {
        "n": int(len(error)),
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "signed_bias_m": float(error.mean()),
        "p90_m": float(np.percentile(absolute, 90)),
        "p95_m": float(np.percentile(absolute, 95)),
        "direction_accuracy": (
            float(np.mean(np.sign(prediction[meaningful]) == np.sign(reference[meaningful])))
            if meaningful.any()
            else float("nan")
        ),
    }


def event_metric_rows(
    predictions: pd.DataFrame,
    *,
    experiment: str,
) -> list[dict[str, object]]:
    """Return per-sequence, macro-sequence, and micro-event metrics."""

    rows: list[dict[str, object]] = []
    sequence_metrics = []
    for sequence, frame in predictions.groupby("sequence_id"):
        frame = frame.sort_values("event_index")
        metrics = _basic_metrics(
            frame["final_predicted_delta_height"].to_numpy(float),
            frame["reference_delta_height"].to_numpy(float),
        )
        event_error = (
            frame["final_predicted_delta_height"].to_numpy(float)
            - frame["reference_delta_height"].to_numpy(float)
        )
        metrics["terminal_net_height_error_m"] = float(event_error.sum())
        metrics["mean_absolute_accumulated_drift_m"] = float(
            np.mean(np.abs(np.cumsum(event_error)))
        )
        sequence_metrics.append(metrics)
        rows.append(
            {
                "experiment": experiment,
                "metric_family": "event",
                "aggregation": "sequence",
                "sequence_id": sequence,
                "horizon": "native_event",
                **metrics,
            }
        )
    metric_names = [
        "mae_m",
        "rmse_m",
        "signed_bias_m",
        "p90_m",
        "p95_m",
        "direction_accuracy",
        "terminal_net_height_error_m",
        "mean_absolute_accumulated_drift_m",
    ]
    macro = {
        name: float(np.nanmean([item[name] for item in sequence_metrics]))
        for name in metric_names
    }
    rows.append(
        {
            "experiment": experiment,
            "metric_family": "event",
            "aggregation": "macro_sequence",
            "sequence_id": "ALL",
            "horizon": "native_event",
            "n": len(sequence_metrics),
            **macro,
        }
    )
    micro = _basic_metrics(
        predictions["final_predicted_delta_height"].to_numpy(float),
        predictions["reference_delta_height"].to_numpy(float),
    )
    all_error = (
        predictions["final_predicted_delta_height"].to_numpy(float)
        - predictions["reference_delta_height"].to_numpy(float)
    )
    rows.append(
        {
            "experiment": experiment,
            "metric_family": "event",
            "aggregation": "micro_event",
            "sequence_id": "ALL",
            "horizon": "native_event",
            **micro,
            "terminal_net_height_error_m": float("nan"),
            "mean_absolute_accumulated_drift_m": float("nan"),
        }
    )
    return rows


def horizon_predictions(
    event_predictions: pd.DataFrame,
    horizons: pd.DataFrame,
    *,
    horizon_column: str,
    horizon_family: str,
) -> pd.DataFrame:
    """Accumulate event predictions over frozen same-sequence horizon indexes."""

    output = []
    by_sequence = {
        sequence: frame.sort_values("event_index").set_index("event_index")
        for sequence, frame in event_predictions.groupby("sequence_id")
    }
    for row in horizons.loc[horizons["valid"]].itertuples(index=False):
        sequence = str(row.sequence_id)
        frame = by_sequence.get(sequence)
        if frame is None:
            continue
        indexes = range(int(row.start_event_index) + 1, int(row.end_event_index) + 1)
        try:
            selected = frame.loc[list(indexes)]
        except KeyError as exc:
            raise ValueError(f"missing predicted event in horizon: {sequence}") from exc
        output.append(
            {
                "sequence_id": sequence,
                "horizon_family": horizon_family,
                "horizon": float(getattr(row, horizon_column)),
                "start_event_index": int(row.start_event_index),
                "end_event_index": int(row.end_event_index),
                "actual_delta_t_s": float(
                    getattr(
                        row,
                        "actual_delta_t_s",
                        getattr(row, "actual_duration_s", np.nan),
                    )
                ),
                "prediction_m": float(
                    selected["final_predicted_delta_height"].sum()
                ),
                "reference_m": float(row.reference_height_delta_m),
            }
        )
    return pd.DataFrame(output)


def horizon_metric_rows(
    horizon_frame: pd.DataFrame,
    *,
    experiment: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (family, horizon), group in horizon_frame.groupby(
        ["horizon_family", "horizon"]
    ):
        sequence_values = []
        for sequence, frame in group.groupby("sequence_id"):
            metrics = _basic_metrics(
                frame["prediction_m"].to_numpy(float),
                frame["reference_m"].to_numpy(float),
            )
            sequence_values.append(metrics)
            rows.append(
                {
                    "experiment": experiment,
                    "metric_family": family,
                    "aggregation": "sequence",
                    "sequence_id": sequence,
                    "horizon": horizon,
                    **metrics,
                    "terminal_net_height_error_m": float("nan"),
                    "mean_absolute_accumulated_drift_m": float("nan"),
                }
            )
        macro = {
            key: float(np.nanmean([item[key] for item in sequence_values]))
            for key in (
                "mae_m",
                "rmse_m",
                "signed_bias_m",
                "p90_m",
                "p95_m",
                "direction_accuracy",
            )
        }
        rows.append(
            {
                "experiment": experiment,
                "metric_family": family,
                "aggregation": "macro_sequence",
                "sequence_id": "ALL",
                "horizon": horizon,
                "n": len(sequence_values),
                **macro,
                "terminal_net_height_error_m": float("nan"),
                "mean_absolute_accumulated_drift_m": float("nan"),
            }
        )
        micro = _basic_metrics(
            group["prediction_m"].to_numpy(float),
            group["reference_m"].to_numpy(float),
        )
        rows.append(
            {
                "experiment": experiment,
                "metric_family": family,
                "aggregation": "micro_window",
                "sequence_id": "ALL",
                "horizon": horizon,
                **micro,
                "terminal_net_height_error_m": float("nan"),
                "mean_absolute_accumulated_drift_m": float("nan"),
            }
        )
    return rows


def residual_autocorrelation_rows(
    predictions: pd.DataFrame,
    *,
    experiment: str,
    lags: Iterable[int] = range(1, 9),
) -> list[dict[str, object]]:
    rows = []
    for sequence, frame in predictions.groupby("sequence_id"):
        frame = frame.sort_values("event_index")
        raw = (
            frame["physical_delta_height"].to_numpy(float)
            - frame["reference_delta_height"].to_numpy(float)
        )
        corrected = (
            frame["final_predicted_delta_height"].to_numpy(float)
            - frame["reference_delta_height"].to_numpy(float)
        )
        for name, values in (("raw_physics", raw), ("corrected", corrected)):
            for lag in lags:
                correlation = (
                    float(np.corrcoef(values[:-lag], values[lag:])[0, 1])
                    if len(values) > lag + 2
                    and np.std(values[:-lag]) > 0
                    and np.std(values[lag:]) > 0
                    else float("nan")
                )
                rows.append(
                    {
                        "experiment": experiment,
                        "sequence_id": sequence,
                        "residual_type": name,
                        "lag": lag,
                        "pair_count": max(0, len(values) - lag),
                        "correlation": correlation,
                    }
                )
    return rows

