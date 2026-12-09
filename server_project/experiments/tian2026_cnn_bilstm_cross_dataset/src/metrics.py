"""Metrics with sequence/run-level aggregation and paired bootstrap intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def regression_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    error = np.asarray(prediction, float) - np.asarray(reference, float)
    return {
        "n": int(len(error)),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(np.square(error)))),
        "bias_m": float(np.mean(error)),
    }


def per_unit_metrics(
    frame: pd.DataFrame, unit: str, prediction: str, reference: str
) -> pd.DataFrame:
    rows = []
    for name, group in frame.groupby(unit, sort=True):
        rows.append({unit: name, **regression_metrics(group[prediction], group[reference])})
    return pd.DataFrame(rows)


def paired_bootstrap_difference(
    baseline: np.ndarray,
    candidate: np.ndarray,
    repetitions: int = 10_000,
    seed: int = 1_100_314,
) -> dict[str, Any]:
    difference = np.asarray(candidate, float) - np.asarray(baseline, float)
    if len(difference) == 0 or not np.isfinite(difference).all():
        raise ValueError("paired bootstrap received invalid values")
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions, float)
    for start in range(0, repetitions, 1000):
        stop = min(start + 1000, repetitions)
        indexes = rng.integers(0, len(difference), size=(stop - start, len(difference)))
        means[start:stop] = difference[indexes].mean(axis=1)
    return {
        "candidate_minus_comparator_mean_m": float(difference.mean()),
        "bootstrap_95_ci_low_m": float(np.quantile(means, 0.025)),
        "bootstrap_95_ci_high_m": float(np.quantile(means, 0.975)),
        "paired_units": int(len(difference)),
        "bootstrap_repetitions": int(repetitions),
        "bootstrap_seed": int(seed),
    }
