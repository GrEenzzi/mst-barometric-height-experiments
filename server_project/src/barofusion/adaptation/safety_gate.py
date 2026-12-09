"""Source-frozen gates and correction bounds for target adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class SafetyResult:
    prediction_m: np.ndarray
    correction_m: np.ndarray
    gate: np.ndarray
    clipped: np.ndarray
    fallback: np.ndarray
    reason: np.ndarray


def shrinkage_gate(score: ArrayLike, source_q95: float) -> np.ndarray:
    if not np.isfinite(source_q95) or source_q95 <= 0:
        raise ValueError("positive source-only threshold required")
    values = np.maximum(np.asarray(score, float), 0.0)
    return np.exp(-np.maximum(values - source_q95, 0.0) / source_q95)


def apply_safe_correction(
    physical_m: ArrayLike,
    correction_m: ArrayLike,
    *,
    gate: ArrayLike | float,
    c_abs_m: float,
    c_rel: float,
    force_fallback: ArrayLike | bool = False,
) -> SafetyResult:
    physical = np.asarray(physical_m, float)
    correction = np.asarray(correction_m, float)
    weight = np.broadcast_to(np.asarray(gate, float), physical.shape).copy()
    fallback = np.broadcast_to(np.asarray(force_fallback, bool), physical.shape).copy()
    if physical.shape != correction.shape or c_abs_m < 0 or c_rel < 0:
        raise ValueError("matching arrays and nonnegative bounds required")
    if np.any((weight < 0) | (weight > 1)):
        raise ValueError("gate must lie in [0,1]")
    invalid = ~np.isfinite(physical) | ~np.isfinite(correction) | ~np.isfinite(weight)
    fallback |= invalid
    bound = c_abs_m + c_rel * np.abs(physical)
    bounded = np.clip(np.nan_to_num(correction), -bound, bound)
    clipped = np.isfinite(correction) & (bounded != correction)
    safe_correction = np.where(fallback, 0.0, weight * bounded)
    reason = np.full(physical.shape, "", dtype=object)
    reason[clipped] = "correction_bound"
    reason[weight < 1.0] = np.where(reason[weight < 1.0] == "", "gate_shrinkage", reason[weight < 1.0] + "+gate_shrinkage")
    reason[fallback] = "fallback_to_fixed_physics"
    return SafetyResult(
        prediction_m=physical + safe_correction,
        correction_m=safe_correction,
        gate=weight,
        clipped=clipped,
        fallback=fallback,
        reason=reason,
    )
