"""Deterministic cluster bootstrap for sequence/run-level inference."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan")
    alpha = (1.0 - float(confidence)) / 2.0
    return tuple(map(float, np.quantile(finite, [alpha, 1.0 - alpha])))


def cluster_bootstrap(
    frame: pd.DataFrame,
    *,
    group_column: str,
    statistic: Callable[[pd.DataFrame], float],
    repetitions: int = 10_000,
    seed: int = 11_700_314,
) -> dict[str, float | int | np.ndarray]:
    """Resample complete declared clusters and evaluate a scalar statistic."""

    if repetitions <= 0 or group_column not in frame:
        raise ValueError("positive repetitions and a declared group column are required")
    groups = [group.copy() for _, group in frame.groupby(group_column, sort=True)]
    if len(groups) < 2:
        raise ValueError("cluster bootstrap requires at least two independent groups")
    point = float(statistic(frame))
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=float)
    cache: dict[tuple[int, ...], float] = {}
    for index in range(repetitions):
        chosen = rng.integers(0, len(groups), len(groups))
        counts = tuple(map(int, np.bincount(chosen, minlength=len(groups))))
        if counts not in cache:
            sample = pd.concat(
                [
                    group
                    for group, count in zip(groups, counts, strict=True)
                    for _ in range(count)
                ],
                ignore_index=True,
            )
            cache[counts] = float(statistic(sample))
        draws[index] = cache[counts]
    lower, upper = percentile_interval(draws)
    return {
        "estimate": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "repetitions": int(repetitions),
        "bootstrap_seed": int(seed),
        "cluster_count": len(groups),
        "observation_count": len(frame),
        "unique_resamples_evaluated": len(cache),
        "draws": draws,
    }


def cluster_mean_ci(
    frame: pd.DataFrame,
    *,
    group_column: str,
    value_column: str,
    repetitions: int = 10_000,
    seed: int = 11_700_314,
) -> dict[str, float | int | np.ndarray]:
    return cluster_bootstrap(
        frame,
        group_column=group_column,
        statistic=lambda sample: float(sample[value_column].mean()),
        repetitions=repetitions,
        seed=seed,
    )
