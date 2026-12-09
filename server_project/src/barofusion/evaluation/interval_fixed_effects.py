"""Within-interval causal contrasts for changing pressure event counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cluster_bootstrap import cluster_bootstrap


def within_interval_slope(
    frame: pd.DataFrame,
    *,
    interval_column: str = "interval_id",
    event_count_column: str = "event_count",
    correction_column: str = "learned_correction_sum_m",
) -> dict[str, float | int]:
    """Demean within physical interval and fit a no-intercept slope."""

    clean = frame[
        [interval_column, event_count_column, correction_column]
    ].replace([np.inf, -np.inf], np.nan).dropna()
    counts = clean.groupby(interval_column)[event_count_column].transform("count")
    clean = clean.loc[counts >= 2].copy()
    x = clean[event_count_column] - clean.groupby(interval_column)[
        event_count_column
    ].transform("mean")
    y = clean[correction_column] - clean.groupby(interval_column)[
        correction_column
    ].transform("mean")
    denominator = float(np.dot(x, x))
    slope = float(np.dot(x, y) / denominator) if denominator > 0 else float("nan")
    fitted = slope * x.to_numpy(float)
    total = float(np.dot(y, y))
    residual = float(np.sum((y.to_numpy(float) - fitted) ** 2))
    return {
        "beta_event_count": slope,
        "r2_within": 0.0 if total <= 0 else float(1.0 - residual / total),
        "n_observations": len(clean),
        "n_intervals": int(clean[interval_column].nunique()),
    }


def fixed_effect_cluster_ci(
    frame: pd.DataFrame,
    *,
    group_column: str,
    repetitions: int,
    seed: int,
) -> dict[str, float | int | np.ndarray]:
    return cluster_bootstrap(
        frame,
        group_column=group_column,
        statistic=lambda sample: float(within_interval_slope(sample)["beta_event_count"]),
        repetitions=repetitions,
        seed=seed,
    )


def paired_rate_contrast(
    frame: pd.DataFrame,
    *,
    native_label: str = "native",
    controlled_label: str = "causal_0p5hz",
) -> pd.DataFrame:
    """Create native-minus-controlled paired event/correction differences."""

    keys = [
        column
        for column in (
            "dataset",
            "sequence_id",
            "collection_run_id",
            "interval_id",
            "source_seed",
            "model",
            "train_rate",
        )
        if column in frame
    ]
    selected = frame.loc[frame["test_rate"].isin([native_label, controlled_label])]
    wide = selected.pivot_table(
        index=keys,
        columns="test_rate",
        values=["event_count", "learned_correction_sum_m"],
        aggfunc="first",
    ).dropna()
    wide.columns = [f"{value}__{rate}" for value, rate in wide.columns]
    wide = wide.reset_index()
    wide["delta_event_count"] = (
        wide[f"event_count__{native_label}"] - wide[f"event_count__{controlled_label}"]
    )
    wide["delta_correction_m"] = (
        wide[f"learned_correction_sum_m__{native_label}"]
        - wide[f"learned_correction_sum_m__{controlled_label}"]
    )
    return wide


def difference_slope(frame: pd.DataFrame) -> dict[str, float | int]:
    x = frame["delta_event_count"].to_numpy(float)
    y = frame["delta_correction_m"].to_numpy(float)
    denominator = float(np.dot(x, x))
    slope = float(np.dot(x, y) / denominator) if denominator > 0 else float("nan")
    residual = y - slope * x
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "beta_delta_event_count": slope,
        "r2": 0.0 if total <= 0 else float(1.0 - np.sum(residual**2) / total),
        "n_observations": len(frame),
    }
