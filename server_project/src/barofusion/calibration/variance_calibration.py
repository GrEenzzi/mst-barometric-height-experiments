"""Validation-only multiplicative variance calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class VarianceCalibration:
    alpha: float
    objective: str
    fit_split_role: str
    validation_sequences: tuple[str, ...]
    split_hash: str
    fitting_code_commit: str
    horizon_family: str = "event"
    horizon: float | None = None

    def apply(self, variance_m2: np.ndarray | Iterable[float]) -> np.ndarray:
        variance = np.asarray(variance_m2, dtype=float)
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError("calibration requires finite positive variance")
        result = self.alpha * variance
        if not np.isfinite(result).all() or np.any(result <= 0):
            raise FloatingPointError("calibrated variance is invalid")
        return result

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["validation_sequences"] = list(self.validation_sequences)
        return result


def fit_variance_scale(
    errors_m: np.ndarray | Iterable[float],
    variance_m2: np.ndarray | Iterable[float],
    *,
    split_role: str,
    validation_sequences: Iterable[str],
    split_hash: str,
    fitting_code_commit: str,
    horizon_family: str = "event",
    horizon: float | None = None,
    objective: str = "gaussian_nll",
    alpha_bounds: tuple[float, float] = (0.05, 20.0),
) -> VarianceCalibration:
    """Fit the analytic Gaussian-NLL scale using validation labels only."""

    if split_role != "validation":
        raise PermissionError("variance calibration may only read validation labels")
    if objective != "gaussian_nll":
        raise ValueError("Phase 7 preregisters gaussian_nll calibration")
    errors = np.asarray(errors_m, dtype=float)
    variance = np.asarray(variance_m2, dtype=float)
    valid = np.isfinite(errors) & np.isfinite(variance) & (variance > 0)
    if not np.any(valid):
        raise ValueError("no valid validation residuals for calibration")
    alpha = float(np.mean(errors[valid] ** 2 / variance[valid]))
    alpha = float(np.clip(alpha, alpha_bounds[0], alpha_bounds[1]))
    return VarianceCalibration(
        alpha=alpha,
        objective=objective,
        fit_split_role=split_role,
        validation_sequences=tuple(sorted(map(str, validation_sequences))),
        split_hash=str(split_hash),
        fitting_code_commit=str(fitting_code_commit),
        horizon_family=str(horizon_family),
        horizon=None if horizon is None else float(horizon),
    )


def fit_horizon_scales(
    records: Iterable[dict[str, object]],
    *,
    split_role: str,
    validation_sequences: Iterable[str],
    split_hash: str,
    fitting_code_commit: str,
    objective: str = "gaussian_nll",
) -> dict[tuple[str, float], VarianceCalibration]:
    if split_role != "validation":
        raise PermissionError("horizon calibration may only read validation labels")
    rows = list(records)
    result: dict[tuple[str, float], VarianceCalibration] = {}
    keys = sorted({(str(row["horizon_family"]), float(row["horizon"])) for row in rows})
    for family, horizon in keys:
        selected = [
            row
            for row in rows
            if str(row["horizon_family"]) == family
            and float(row["horizon"]) == horizon
        ]
        result[(family, horizon)] = fit_variance_scale(
            [float(row["error_m"]) for row in selected],
            [float(row["variance_m2"]) for row in selected],
            split_role=split_role,
            validation_sequences=validation_sequences,
            split_hash=split_hash,
            fitting_code_commit=fitting_code_commit,
            horizon_family=family,
            horizon=horizon,
            objective=objective,
        )
    return result
