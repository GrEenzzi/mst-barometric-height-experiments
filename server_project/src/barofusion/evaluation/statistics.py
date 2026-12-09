"""Grouped descriptive statistics used by the Phase-4 feasibility audit."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def grouped_bootstrap_ci(
    frame: pd.DataFrame,
    *,
    group_column: str,
    value_column: str,
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 20260728,
) -> dict[str, float | int]:
    """Cluster-bootstrap a scalar by resampling complete declared groups."""

    clean = frame[[group_column, value_column]].dropna().copy()
    groups = clean[group_column].astype(str).unique()
    if not len(clean):
        raise ValueError("no finite observations")
    estimate = float(statistic(clean[value_column].to_numpy(float)))
    if len(groups) < 2:
        return {
            "estimate": estimate,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_groups": int(len(groups)),
            "n_resamples": 0,
            "seed": int(seed),
        }
    group_text = clean[group_column].astype(str)
    by_group = {
        group: clean.loc[group_text == group, value_column].to_numpy(float)
        for group in groups
    }
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        selected = rng.choice(groups, size=len(groups), replace=True)
        samples[index] = statistic(
            np.concatenate([by_group[group] for group in selected])
        )
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(samples, alpha)),
        "ci_high": float(np.quantile(samples, 1.0 - alpha)),
        "n_groups": int(len(groups)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def grouped_correlation(
    frame: pd.DataFrame, *, x_column: str, y_column: str
) -> dict[str, float | int]:
    clean = frame[[x_column, y_column]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    correlation = (
        float(clean[x_column].corr(clean[y_column]))
        if len(clean) >= 3
        and clean[x_column].std() > 0
        and clean[y_column].std() > 0
        else float("nan")
    )
    return {"n": int(len(clean)), "pearson_r": correlation}
