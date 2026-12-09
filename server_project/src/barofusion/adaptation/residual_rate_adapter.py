"""Low-dimensional, bounded adaptation of a source residual-rate model."""

from __future__ import annotations

from numpy.typing import ArrayLike
import numpy as np

from .physical_calibration import CalibrationResult, _arrays, _ridge


def fit_rate_bias(
    source_correction_m: ArrayLike,
    duration_s: ArrayLike,
    physical_m: ArrayLike,
    target_m: ArrayLike,
    *,
    ridge: float,
    max_condition: float = 1e8,
) -> CalibrationResult:
    source, duration, physical, target = _arrays(
        source_correction_m, duration_s, physical_m, target_m
    )
    return _ridge(
        duration[:, None], target - physical - source,
        prior=np.array([0.0]), ridge=ridge, names=("beta",),
        max_condition=max_condition,
    )


def fit_rate_affine(
    source_correction_m: ArrayLike,
    duration_s: ArrayLike,
    physical_m: ArrayLike,
    target_m: ArrayLike,
    *,
    ridge: float,
    max_condition: float = 1e8,
) -> CalibrationResult:
    source, duration, physical, target = _arrays(
        source_correction_m, duration_s, physical_m, target_m
    )
    # Solve for delta_gamma and beta around the safe prior gamma=1, beta=0.
    inner = _ridge(
        np.column_stack([source, duration]), target - physical - source,
        prior=np.array([0.0, 0.0]), ridge=ridge,
        names=("delta_gamma", "beta"), max_condition=max_condition,
    )
    params = {"gamma": 1.0 + inner.parameters["delta_gamma"], "beta": inner.parameters["beta"]}
    errors = {"gamma": inner.standard_errors["delta_gamma"], "beta": inner.standard_errors["beta"]}
    return CalibrationResult(
        params, inner.condition_number, errors, inner.support_count,
        inner.ridge, inner.ill_conditioned, inner.fallback_reason,
    )


def adapt_event_rates(
    source_rate_mps: ArrayLike,
    *,
    gamma: float = 1.0,
    beta_mps: float = 0.0,
    q_max_mps: float,
) -> tuple[np.ndarray, np.ndarray]:
    if q_max_mps <= 0:
        raise ValueError("q_max_mps must be positive")
    raw = gamma * np.asarray(source_rate_mps, float) + beta_mps
    clipped = np.clip(raw, -q_max_mps, q_max_mps)
    return clipped, raw != clipped
