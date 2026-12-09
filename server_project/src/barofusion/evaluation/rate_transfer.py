"""Frozen-interval aggregation and train/test rate-transfer summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_event_corrections(
    intervals: pd.DataFrame,
    events: pd.DataFrame,
    *,
    correction_column: str,
) -> pd.DataFrame:
    """Sum only complete controlled increments inside frozen native endpoints."""

    event_by_sequence = {
        str(sequence): group.copy()
        for sequence, group in events.groupby("sequence_id", sort=False)
    }
    rows = []
    for interval in intervals.to_dict("records"):
        frame = event_by_sequence[str(interval["sequence_id"])]
        source = frame["source_baro_event_index"].to_numpy(int)
        previous = frame["previous_source_baro_event_index"].fillna(-1).to_numpy(int)
        mask = (
            (source > int(interval["start_source_event_index"]))
            & (source <= int(interval["end_source_event_index"]))
            & (previous >= int(interval["start_source_event_index"]))
        )
        correction = frame.loc[mask, correction_column].to_numpy(float)
        total = float(correction.sum())
        row = dict(interval)
        row.update(
            {
                "event_count": int(mask.sum()),
                "event_rate_hz": float(mask.sum() / max(interval["duration_s"], 1e-12)),
                "learned_correction_sum_m": total,
                "prediction_m": float(interval["physical_prediction_m"] + total),
                "signed_error_m": float(
                    interval["physical_prediction_m"] + total - interval["delta_height_gt_m"]
                ),
                "absolute_error_m": abs(
                    interval["physical_prediction_m"] + total - interval["delta_height_gt_m"]
                ),
                "correction_per_event_m": total / max(int(mask.sum()), 1),
                "correction_per_second_mps": total / max(interval["duration_s"], 1e-12),
                "pressure_coverage": min(
                    1.0,
                    max(
                        0.0,
                        float(frame.loc[mask, "delta_t_s"].sum())
                        / max(interval["duration_s"], 1e-12),
                    ),
                ),
                "supported": bool(mask.sum() >= 1),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def sequence_rate_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "model",
        "source_fold",
        "source_seed",
        "train_rate",
        "test_rate",
        "sequence_id",
        "tau_s",
    ]
    eligible = frame.loc[frame["supported"]].copy()
    drift_keys = [column for column in keys if column != "tau_s"]
    drift_rows = []
    primary = eligible.loc[eligible["is_primary_nonoverlap_interval"].fillna(False)]
    for values, group in primary.groupby(drift_keys, dropna=False):
        group = group.sort_values(["start_time_s", "end_time_s"])
        error = group["signed_error_m"].to_numpy(float)
        drift_rows.append(
            {
                **dict(zip(drift_keys, values, strict=True)),
                "terminal_error_m": float(abs(error.sum())),
                "cumulative_drift_m": float(np.mean(np.abs(np.cumsum(error)))),
                "terminal_covered_interval_count": len(group),
            }
        )
    drift = pd.DataFrame(drift_rows)
    rows = []
    for values, group in eligible.groupby(keys, dropna=False):
        group = group.sort_values(["start_time_s", "end_time_s"])
        row = dict(zip(keys, values, strict=True))
        error = group["signed_error_m"].to_numpy(float)
        absolute = np.abs(error)
        physical_error = (
            group["physical_prediction_m"] - group["delta_height_gt_m"]
        ).abs()
        row.update(
            {
                "interval_count": len(group),
                "mae_m": float(absolute.mean()),
                "rmse_m": float(np.sqrt(np.mean(error**2))),
                "signed_bias_m": float(error.mean()),
                "p90_m": float(np.quantile(absolute, 0.90)),
                "p95_m": float(np.quantile(absolute, 0.95)),
                "catastrophic_error_rate": float(np.mean(absolute >= 2.0)),
                "negative_transfer_rate": float(
                    np.mean(absolute > 1.10 * physical_error.clip(lower=1e-6))
                ),
                "mean_event_count": float(group["event_count"].mean()),
                "mean_correction_per_event_m": float(
                    group["correction_per_event_m"].mean()
                ),
                "mean_correction_per_second_mps": float(
                    group["correction_per_second_mps"].mean()
                ),
                "mean_accumulated_correction_m": float(
                    group["learned_correction_sum_m"].mean()
                ),
            }
        )
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(drift):
        result = result.merge(drift, on=drift_keys, how="left", validate="many_to_one")
    return result


def mismatch_penalties(sequence_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute the two preregistered mismatch directions without model selection."""

    rows = []
    metrics = ["rmse_m", "terminal_error_m", "cumulative_drift_m"]
    directions = [
        ("native_train", "native", "causal_0p5hz"),
        ("0p5_train", "causal_0p5hz", "native"),
    ]
    index_keys = ["model", "source_fold", "source_seed", "sequence_id", "tau_s"]
    for direction, train_rate, mismatch_rate in directions:
        matched_rate = train_rate
        selected = sequence_metrics.loc[sequence_metrics["train_rate"].eq(train_rate)]
        for keys, group in selected.groupby(index_keys, dropna=False):
            by_rate = group.set_index("test_rate")
            if matched_rate not in by_rate.index or mismatch_rate not in by_rate.index:
                continue
            for metric in metrics:
                if metric == "rmse_m" and float(keys[-1]) not in {8.0, 16.0}:
                    continue
                if metric != "rmse_m" and float(keys[-1]) != 16.0:
                    continue
                matched = float(by_rate.loc[matched_rate, metric])
                mismatch = float(by_rate.loc[mismatch_rate, metric])
                row = dict(zip(index_keys, keys, strict=True))
                row.update(
                    {
                        "direction": direction,
                        "metric": metric,
                        "matched_error": matched,
                        "mismatch_error": mismatch,
                        "penalty": mismatch - matched,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)
