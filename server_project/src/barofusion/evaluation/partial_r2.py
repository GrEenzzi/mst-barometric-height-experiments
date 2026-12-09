"""OLS effect sizes and correctly nested partial-R-squared differences."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ols_r2(y: np.ndarray, x: np.ndarray, *, intercept: bool = True) -> float:
    response = np.asarray(y, dtype=float)
    design = np.asarray(x, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if len(response) != len(design) or not len(response):
        raise ValueError("response/design length mismatch")
    finite = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[finite], design[finite]
    if intercept:
        design = np.column_stack([np.ones(len(design)), design])
    fitted = design @ np.linalg.lstsq(design, response, rcond=None)[0]
    total = float(np.sum((response - response.mean()) ** 2))
    residual = float(np.sum((response - fitted) ** 2))
    return 0.0 if total <= 0 else float(1.0 - residual / total)


def partial_r2(
    frame: pd.DataFrame,
    *,
    response: str,
    predictors: list[str],
    tested_predictor: str,
) -> dict[str, float | int]:
    """Return R2(full)-R2(the same model with the tested term removed)."""

    if tested_predictor not in predictors or len(predictors) < 2:
        raise ValueError("tested predictor must be in a nested full model")
    columns = [response, *predictors]
    clean = frame[columns].replace([np.inf, -np.inf], np.nan).dropna()
    full = ols_r2(clean[response].to_numpy(float), clean[predictors].to_numpy(float))
    reduced_predictors = [name for name in predictors if name != tested_predictor]
    reduced = ols_r2(
        clean[response].to_numpy(float), clean[reduced_predictors].to_numpy(float)
    )
    return {
        "r2_full": full,
        "r2_reduced": reduced,
        "partial_r2": float(full - reduced),
        "n_observations": len(clean),
    }
