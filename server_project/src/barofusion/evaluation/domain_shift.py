"""Label-free distribution-shift metrics and frozen safety gates."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def population_stability_index(
    source: ArrayLike, target: ArrayLike, *, bins: int = 10, epsilon: float = 1e-6
) -> float:
    source_array = np.asarray(source, float)
    target_array = np.asarray(target, float)
    source_array = source_array[np.isfinite(source_array)]
    target_array = target_array[np.isfinite(target_array)]
    if not len(source_array) or not len(target_array):
        return float("nan")
    edges = np.unique(np.quantile(source_array, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.allclose(source_array[0], target_array) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    source_hist = np.histogram(source_array, bins=edges)[0] / len(source_array)
    target_hist = np.histogram(target_array, bins=edges)[0] / len(target_array)
    source_hist = np.clip(source_hist, epsilon, None)
    target_hist = np.clip(target_hist, epsilon, None)
    return float(np.sum((target_hist - source_hist) * np.log(target_hist / source_hist)))


def standardized_shift(source: ArrayLike, target: ArrayLike) -> float:
    source_array = np.asarray(source, float)
    target_array = np.asarray(target, float)
    source_array = source_array[np.isfinite(source_array)]
    target_array = target_array[np.isfinite(target_array)]
    if not len(source_array) or not len(target_array):
        return float("nan")
    scale = max(float(np.std(source_array)), 1e-12)
    return float((np.mean(target_array) - np.mean(source_array)) / scale)


def source_domain_statistics(features: ArrayLike) -> dict[str, np.ndarray]:
    values = np.asarray(features, float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("finite two-dimensional source features required")
    return {
        "mean": values.mean(axis=0),
        "std": np.maximum(values.std(axis=0), 1e-8),
        "lower": np.quantile(values, 0.01, axis=0),
        "upper": np.quantile(values, 0.99, axis=0),
    }


def ood_score(features: ArrayLike, statistics: dict[str, ArrayLike]) -> np.ndarray:
    """Feature-average excess beyond source z=3 and source 1--99% range."""

    values = np.asarray(features, float)
    mean = np.asarray(statistics["mean"], float)
    std = np.asarray(statistics["std"], float)
    lower = np.asarray(statistics["lower"], float)
    upper = np.asarray(statistics["upper"], float)
    z_excess = np.maximum(np.abs((values - mean) / std) - 3.0, 0.0)
    outside = ((values < lower) | (values > upper)).astype(float)
    return np.mean(z_excess + outside, axis=1)


def frozen_shrinkage_gate(score: ArrayLike, source_validation_q95: float) -> np.ndarray:
    """Monotone source-calibrated gate; source-like scores retain correction.

    Scores at or below the source-validation 95th percentile map to one.  Only
    excess OOD evidence causes exponential shrinkage.
    """

    if not np.isfinite(source_validation_q95) or source_validation_q95 <= 0:
        raise ValueError("positive source validation scale required")
    values = np.maximum(np.asarray(score, float), 0.0)
    excess = np.maximum(values - float(source_validation_q95), 0.0)
    return np.exp(-excess / float(source_validation_q95))


def apply_residual_gate(
    physical_delta_height: ArrayLike, correction: ArrayLike, gate: ArrayLike
) -> np.ndarray:
    physical = np.asarray(physical_delta_height, float)
    residual = np.asarray(correction, float)
    weight = np.asarray(gate, float)
    if np.any((weight < 0) | (weight > 1)):
        raise ValueError("gate must lie in [0,1]")
    return physical + weight * residual


def causal_downsample_indices(timestamps_s: ArrayLike, *, mode: str) -> np.ndarray:
    """Label-independent indexes for a roughly 1 Hz diagnostic stream."""

    timestamp = np.asarray(timestamps_s, float)
    if timestamp.ndim != 1 or len(timestamp) == 0 or np.any(np.diff(timestamp) < 0):
        raise ValueError("nonempty monotone timestamps required")
    if mode == "causal_1hz":
        selected = [0]
        for index in range(1, len(timestamp)):
            if timestamp[index] - timestamp[selected[-1]] >= 1.0:
                selected.append(index)
    elif mode == "fixed_1s_bins":
        bins = np.floor(timestamp - timestamp[0]).astype(np.int64)
        selected = []
        for bin_id in np.unique(bins):
            selected.append(int(np.flatnonzero(bins == bin_id)[-1]))
    else:
        raise ValueError(f"unknown diagnostic sampling mode: {mode}")
    if selected[-1] != len(timestamp) - 1:
        selected.append(len(timestamp) - 1)
    return np.asarray(sorted(set(selected)), dtype=np.int64)
