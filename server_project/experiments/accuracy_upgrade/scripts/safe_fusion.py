"""Validation-only conservative blending and cross-fitted reliability gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize
from scipy.special import expit

GATE_FEATURES = (
    "correction_magnitude",
    "ensemble_disagreement",
    "event_count",
    "realized_event_rate",
    "pressure_slope",
    "pressure_curvature",
    "imu_activity",
    "anomaly_score",
    "source_ood_score",
    "duration",
    "predicted_variance",
)


@dataclass(frozen=True)
class GateFit:
    feature_center: np.ndarray
    feature_scale: np.ndarray
    coefficient: np.ndarray
    intercept: float
    penalty: float
    feature_names: tuple[str, ...]
    sequence_count: int
    objective: float
    converged: bool


def sequence_crossfit_plan(
    sequences: list[str] | tuple[str, ...], *, folds: int = 3
) -> list[dict[str, tuple[str, ...]]]:
    groups = np.asarray(sorted(set(map(str, sequences))), dtype=object)
    if len(groups) < 3:
        raise ValueError("cross-fitting requires at least three complete sequences")
    splitter = GroupKFold(n_splits=min(int(folds), len(groups)))
    plan = []
    for train, validation in splitter.split(groups, groups=groups):
        train_groups = tuple(groups[train].tolist())
        validation_groups = tuple(groups[validation].tolist())
        if set(train_groups) & set(validation_groups):
            raise AssertionError("cross-fit group leakage")
        plan.append({"train": train_groups, "prediction": validation_groups})
    if sorted(item for split in plan for item in split["prediction"]) != sorted(groups):
        raise AssertionError("cross-fit predictions do not cover each sequence once")
    return plan


def verify_cross_fitted_predictions(frame: pd.DataFrame) -> None:
    required = {"sequence_id", "base_training_sequences"}
    if required - set(frame):
        raise ValueError("cross-fitted prediction provenance is missing")
    for row in frame.itertuples(index=False):
        training = set(str(row.base_training_sequences).split(";"))
        if str(row.sequence_id) in training:
            raise ValueError("gate row was predicted by a learner trained on that sequence")


def best_scalar_shrinkage(
    frame: pd.DataFrame,
    *,
    coefficients: list[float] | tuple[float, ...],
) -> tuple[float, pd.DataFrame]:
    required = {"physics_prediction_m", "learned_prediction_m", "reference_m", "sequence_id"}
    if required - set(frame):
        raise ValueError("blend calibration frame is incomplete")
    rows = []
    for coefficient in coefficients:
        value = float(coefficient)
        prediction = frame["physics_prediction_m"] + value * (
            frame["learned_prediction_m"] - frame["physics_prediction_m"]
        )
        absolute = np.abs(prediction - frame["reference_m"])
        per_sequence = pd.DataFrame(
            {"sequence_id": frame["sequence_id"], "absolute": absolute}
        ).groupby("sequence_id")["absolute"].mean()
        rows.append(
            {
                "coefficient": value,
                "sequence_macro_mae_m": float(per_sequence.mean()),
            }
        )
    audit = pd.DataFrame(rows)
    best = audit.sort_values(["sequence_macro_mae_m", "coefficient"]).iloc[0]
    return float(best["coefficient"]), audit


def fit_gate(
    frame: pd.DataFrame,
    *,
    penalty: float,
) -> GateFit:
    verify_cross_fitted_predictions(frame)
    missing = set(GATE_FEATURES) - set(frame)
    if missing:
        raise ValueError(f"gate features missing: {sorted(missing)}")
    features = frame[list(GATE_FEATURES)].to_numpy(float)
    if not np.isfinite(features).all():
        raise ValueError("gate training features are nonfinite")
    center = features.mean(axis=0)
    scale = features.std(axis=0, ddof=0)
    scale[scale < 1e-8] = 1.0
    design = (features - center) / scale
    physics = frame["physics_prediction_m"].to_numpy(float)
    learned = frame["learned_prediction_m"].to_numpy(float)
    reference = frame["reference_m"].to_numpy(float)
    correction = learned - physics
    delta = 0.10

    def objective(parameters: np.ndarray) -> float:
        gate = expit(design @ parameters[:-1] + parameters[-1])
        error = physics + gate * correction - reference
        absolute = np.abs(error)
        huber = np.where(
            absolute <= delta,
            0.5 * np.square(error),
            delta * (absolute - 0.5 * delta),
        )
        ridge = 1e-6 * float(np.sum(np.square(parameters[:-1])))
        return float(np.mean(huber) + float(penalty) * np.mean(gate) + ridge)

    initial = np.zeros(design.shape[1] + 1, dtype=float)
    initial[-1] = -2.0  # conservative initial fallback probability
    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("gate optimization produced a nonfinite fit")
    return GateFit(
        feature_center=center,
        feature_scale=scale,
        coefficient=np.asarray(result.x[:-1], dtype=float),
        intercept=float(result.x[-1]),
        penalty=float(penalty),
        feature_names=GATE_FEATURES,
        sequence_count=int(frame["sequence_id"].nunique()),
        objective=float(result.fun),
        converged=bool(result.success),
    )


def apply_gate(fit: GateFit, frame: pd.DataFrame) -> np.ndarray:
    missing = set(fit.feature_names) - set(frame)
    if missing:
        raise ValueError(f"deployment gate features missing: {sorted(missing)}")
    features = frame[list(fit.feature_names)].to_numpy(float)
    if not np.isfinite(features).all():
        raise ValueError("gate deployment features are nonfinite")
    normalized = (features - fit.feature_center) / fit.feature_scale
    gate = expit(normalized @ fit.coefficient + fit.intercept)
    return np.clip(gate, 0.0, 1.0)
