"""Regularized physical calibration from complete sparse anchor intervals.

Every fitting function accepts support arrays only.  Query labels are not part
of the API, which makes target-run leakage difficult to introduce accidentally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CalibrationResult:
    parameters: dict[str, float]
    condition_number: float
    standard_errors: dict[str, float]
    support_count: int
    ridge: float
    ill_conditioned: bool
    fallback_reason: str


def _arrays(*values: ArrayLike) -> list[np.ndarray]:
    arrays = [np.asarray(value, dtype=float).reshape(-1) for value in values]
    if not arrays or not len(arrays[0]) or any(len(item) != len(arrays[0]) for item in arrays):
        raise ValueError("nonempty support arrays of equal length required")
    if any(not np.isfinite(item).all() for item in arrays):
        raise ValueError("support arrays must be finite")
    return arrays


def _ridge(
    design: np.ndarray,
    target: np.ndarray,
    *,
    prior: np.ndarray,
    ridge: float,
    names: tuple[str, ...],
    max_condition: float,
) -> CalibrationResult:
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    rhs = design.T @ target + ridge * prior
    condition = float(np.linalg.cond(gram))
    ill = not np.isfinite(condition) or condition > max_condition
    if ill:
        estimate = prior.copy()
        reason = "ill_conditioned_design"
    else:
        estimate = np.linalg.solve(gram, rhs)
        reason = ""
    residual = target - design @ estimate
    dof = max(len(target) - design.shape[1], 1)
    variance = float(residual @ residual / dof)
    covariance = variance * np.linalg.pinv(gram)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return CalibrationResult(
        parameters={name: float(value) for name, value in zip(names, estimate, strict=True)},
        condition_number=condition,
        standard_errors={name: float(value) for name, value in zip(names, standard_errors, strict=True)},
        support_count=len(target),
        ridge=float(ridge),
        ill_conditioned=ill,
        fallback_reason=reason,
    )


def fit_scale_only(
    physical_m: ArrayLike,
    target_m: ArrayLike,
    *,
    ridge: float,
    max_condition: float = 1e8,
) -> CalibrationResult:
    physical, target = _arrays(physical_m, target_m)
    result = _ridge(
        physical[:, None], target, prior=np.array([1.0]), ridge=ridge,
        names=("a",), max_condition=max_condition,
    )
    a = max(result.parameters["a"], 1e-6)
    return CalibrationResult(
        {"a": a}, result.condition_number, result.standard_errors,
        result.support_count, result.ridge, result.ill_conditioned,
        result.fallback_reason or ("positive_scale_projection" if a != result.parameters["a"] else ""),
    )


def fit_drift_only(
    physical_m: ArrayLike,
    duration_s: ArrayLike,
    target_m: ArrayLike,
    *,
    ridge: float,
    max_condition: float = 1e8,
) -> CalibrationResult:
    physical, duration, target = _arrays(physical_m, duration_s, target_m)
    return _ridge(
        duration[:, None], target - physical, prior=np.array([0.0]), ridge=ridge,
        names=("b",), max_condition=max_condition,
    )


def fit_scale_drift(
    physical_m: ArrayLike,
    duration_s: ArrayLike,
    target_m: ArrayLike,
    *,
    ridge: float,
    max_condition: float = 1e8,
) -> CalibrationResult:
    physical, duration, target = _arrays(physical_m, duration_s, target_m)
    result = _ridge(
        np.column_stack([physical, duration]), target,
        prior=np.array([1.0, 0.0]), ridge=ridge,
        names=("a", "b"), max_condition=max_condition,
    )
    a = max(result.parameters["a"], 1e-6)
    params = dict(result.parameters)
    params["a"] = a
    return CalibrationResult(
        params, result.condition_number, result.standard_errors,
        result.support_count, result.ridge, result.ill_conditioned,
        result.fallback_reason or ("positive_scale_projection" if a != result.parameters["a"] else ""),
    )
