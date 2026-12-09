"""Training-group-only global calibration for physical height increments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class FrozenCalibration:
    """Immutable parameters fit on explicitly recorded training groups."""

    model: Literal["scale_only", "scale_plus_drift"]
    scale_a: float
    drift_b_mps: float
    train_groups: tuple[str, ...]
    fit_sample_count: int
    fit_weight_sum: float
    protocol_hash: str

    def predict(
        self, physical_delta_m: ArrayLike, delta_t_s: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        physical = np.asarray(physical_delta_m, dtype=np.float64)
        if delta_t_s is None:
            duration = np.zeros_like(physical)
        else:
            duration = np.asarray(delta_t_s, dtype=np.float64)
            if duration.shape != physical.shape:
                raise ValueError("delta_t_s shape must match physical_delta_m")
        return self.scale_a * physical + self.drift_b_mps * duration

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _fit_inputs(
    physical_delta_m: ArrayLike,
    reference_delta_m: ArrayLike,
    sample_weight: ArrayLike | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    physical = np.asarray(physical_delta_m, dtype=np.float64)
    reference = np.asarray(reference_delta_m, dtype=np.float64)
    if physical.ndim != 1 or reference.shape != physical.shape:
        raise ValueError("physical and reference arrays must be equal-length vectors")
    weight = (
        np.ones_like(physical)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    if weight.shape != physical.shape:
        raise ValueError("sample_weight shape must match observations")
    valid = (
        np.isfinite(physical)
        & np.isfinite(reference)
        & np.isfinite(weight)
        & (weight > 0)
    )
    if not np.any(valid):
        raise ValueError("no valid positive-weight training observations")
    return physical[valid], reference[valid], weight[valid], valid


def _protocol_hash(model: str, groups: tuple[str, ...], sample_count: int) -> str:
    payload = f"{model}|{'|'.join(groups)}|{sample_count}".encode()
    return sha256(payload).hexdigest()


def fit_scale_only(
    physical_delta_m: ArrayLike,
    reference_delta_m: ArrayLike,
    *,
    train_groups: list[str] | tuple[str, ...],
    sample_weight: ArrayLike | None = None,
    minimum_scale: float = 1e-8,
) -> FrozenCalibration:
    """Fit positive global scale a on training observations only."""

    physical, reference, weight, _ = _fit_inputs(
        physical_delta_m, reference_delta_m, sample_weight
    )
    denominator = float(np.sum(weight * physical * physical))
    if denominator <= 0:
        raise ValueError("training physical deltas contain no scale information")
    scale = max(minimum_scale, float(np.sum(weight * physical * reference) / denominator))
    groups = tuple(sorted(set(map(str, train_groups))))
    if not groups:
        raise ValueError("train_groups must be recorded")
    return FrozenCalibration(
        model="scale_only",
        scale_a=scale,
        drift_b_mps=0.0,
        train_groups=groups,
        fit_sample_count=len(physical),
        fit_weight_sum=float(weight.sum()),
        protocol_hash=_protocol_hash("scale_only", groups, len(physical)),
    )


def fit_scale_plus_drift(
    physical_delta_m: ArrayLike,
    reference_delta_m: ArrayLike,
    delta_t_s: ArrayLike,
    *,
    train_groups: list[str] | tuple[str, ...],
    sample_weight: ArrayLike | None = None,
    minimum_scale: float = 1e-8,
) -> FrozenCalibration:
    """Fit delta_h=a*physical+b*delta_t, a positive, on training only."""

    duration_all = np.asarray(delta_t_s, dtype=np.float64)
    if duration_all.shape != np.asarray(physical_delta_m).shape:
        raise ValueError("delta_t_s shape must match physical observations")
    physical, reference, weight, valid = _fit_inputs(
        physical_delta_m, reference_delta_m, sample_weight
    )
    duration = duration_all[valid]
    if np.any(~np.isfinite(duration)) or np.any(duration < 0):
        raise ValueError("training durations must be finite and non-negative")
    root_weight = np.sqrt(weight)
    design = np.column_stack([physical, duration]) * root_weight[:, None]
    target = reference * root_weight
    fit = lsq_linear(
        design,
        target,
        bounds=([minimum_scale, -np.inf], [np.inf, np.inf]),
        lsmr_tol="auto",
    )
    if not fit.success:
        raise RuntimeError(f"calibration failed: {fit.message}")
    groups = tuple(sorted(set(map(str, train_groups))))
    if not groups:
        raise ValueError("train_groups must be recorded")
    return FrozenCalibration(
        model="scale_plus_drift",
        scale_a=float(fit.x[0]),
        drift_b_mps=float(fit.x[1]),
        train_groups=groups,
        fit_sample_count=len(physical),
        fit_weight_sum=float(weight.sum()),
        protocol_hash=_protocol_hash("scale_plus_drift", groups, len(physical)),
    )


def assert_disjoint_groups(train_groups: ArrayLike, test_groups: ArrayLike) -> None:
    overlap = set(map(str, train_groups)) & set(map(str, test_groups))
    if overlap:
        raise ValueError(f"train/test group leakage: {sorted(overlap)}")


def apply_frozen_to_test(
    calibration: FrozenCalibration,
    test_physical_delta_m: ArrayLike,
    test_delta_t_s: ArrayLike,
    *,
    test_groups: list[str] | tuple[str, ...],
) -> NDArray[np.float64]:
    """Apply frozen parameters; this API intentionally accepts no test labels."""

    assert_disjoint_groups(calibration.train_groups, test_groups)
    return calibration.predict(test_physical_delta_m, test_delta_t_s)
