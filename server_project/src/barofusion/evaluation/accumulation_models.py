"""Interval-level accumulation regressions and leakage-free cross-prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from .partial_r2 import ols_r2


def _fit(
    frame: pd.DataFrame,
    response: str,
    predictors: list[str],
    *,
    robust: bool = False,
) -> dict[str, object]:
    clean = frame[[response, *predictors]].replace([np.inf, -np.inf], np.nan).dropna()
    x = clean[predictors].to_numpy(float)
    y = clean[response].to_numpy(float)
    if robust:
        estimator = HuberRegressor(max_iter=500).fit(x, y)
        coefficient = estimator.coef_
        intercept = float(estimator.intercept_)
        fitted = estimator.predict(x)
    else:
        design = np.column_stack([np.ones(len(x)), x])
        solution = np.linalg.lstsq(design, y, rcond=None)[0]
        intercept, coefficient = float(solution[0]), solution[1:]
        fitted = design @ solution
    total = float(np.sum((y - y.mean()) ** 2))
    r2 = 0.0 if total <= 0 else float(1.0 - np.sum((y - fitted) ** 2) / total)
    scale = np.std(x, axis=0, ddof=0)
    response_scale = max(float(np.std(y, ddof=0)), 1e-12)
    standardized = coefficient * scale / response_scale
    return {
        "intercept": intercept,
        "coefficients": dict(zip(predictors, map(float, coefficient), strict=True)),
        "standardized_coefficients": dict(
            zip(predictors, map(float, standardized), strict=True)
        ),
        "r2": r2,
        "n_observations": len(clean),
    }


def fit_registered_models(frame: pd.DataFrame, *, robust: bool = False) -> pd.DataFrame:
    """Fit the five preregistered interval models on independent rows."""

    data = frame.copy()
    data["abs_delta_height_gt_m"] = data["delta_height_gt_m"].abs()
    data["direction"] = np.sign(data["delta_height_gt_m"])
    data["abs_correction_m"] = data["learned_correction_sum_m"].abs()
    data["abs_error_m"] = data["absolute_error_m"]
    data["physical_error_m"] = (
        data["physical_prediction_m"] - data["delta_height_gt_m"]
    ).abs()
    definitions = {
        "model_1_correction_event_count": (
            "learned_correction_sum_m",
            ["event_count"],
        ),
        "model_2_correction_duration": (
            "learned_correction_sum_m",
            ["duration_s"],
        ),
        "model_3_correction_full": (
            "learned_correction_sum_m",
            ["event_count", "duration_s", "abs_delta_height_gt_m", "direction"],
        ),
        "model_4_abs_correction_full": (
            "abs_correction_m",
            ["event_count", "duration_s", "abs_delta_height_gt_m"],
        ),
        "model_5_abs_error_full": (
            "abs_error_m",
            [
                "event_count",
                "duration_s",
                "abs_delta_height_gt_m",
                "physical_error_m",
            ],
        ),
    }
    rows = []
    for name, (response, predictors) in definitions.items():
        result = _fit(data, response, predictors, robust=robust)
        for predictor, coefficient in result["coefficients"].items():
            rows.append(
                {
                    "regression_model": name,
                    "response": response,
                    "predictor": predictor,
                    "coefficient_raw": coefficient,
                    "coefficient_standardized": result["standardized_coefficients"][predictor],
                    "intercept": result["intercept"],
                    "r2": result["r2"],
                    "n_observations": result["n_observations"],
                    "robust_huber": robust,
                }
            )
    return pd.DataFrame(rows)


def leave_one_group_out_predictions(
    frame: pd.DataFrame,
    *,
    group_column: str,
) -> pd.DataFrame:
    """Predict corrections using rates estimated without the current group."""

    required = {
        group_column,
        "event_count",
        "duration_s",
        "learned_correction_sum_m",
    }
    if not required.issubset(frame):
        raise KeyError(f"missing leave-group-out columns: {sorted(required - set(frame))}")
    rows = []
    for group, held_out in frame.groupby(group_column, sort=True):
        train = frame.loc[frame[group_column].ne(group)]
        if train.empty:
            raise ValueError("leave-group-out requires at least two groups")
        mu_event = float(
            train["learned_correction_sum_m"].sum()
            / max(float(train["event_count"].sum()), 1e-12)
        )
        mu_rate = float(
            train["learned_correction_sum_m"].sum()
            / max(float(train["duration_s"].sum()), 1e-12)
        )
        for record in held_out.to_dict("records"):
            row = dict(record)
            row.update(
                {
                    "held_out_group": group,
                    "mu_event_excluding_group": mu_event,
                    "mu_rate_excluding_group": mu_rate,
                    "predicted_by_event_count_m": float(record["event_count"] * mu_event),
                    "predicted_by_duration_m": float(record["duration_s"] * mu_rate),
                    "current_group_used_for_fit": False,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def prediction_metrics(frame: pd.DataFrame, prediction_column: str) -> dict[str, float | int]:
    observed = frame["learned_correction_sum_m"].to_numpy(float)
    predicted = frame[prediction_column].to_numpy(float)
    error = predicted - observed
    design = np.column_stack([np.ones(len(predicted)), predicted])
    calibration = np.linalg.lstsq(design, observed, rcond=None)[0]
    return {
        "mae_m": float(np.mean(np.abs(error))),
        "r2": ols_r2(observed, predicted),
        "calibration_intercept": float(calibration[0]),
        "calibration_slope": float(calibration[1]),
        "signed_bias_m": float(np.mean(error)),
        "n_observations": len(frame),
    }
