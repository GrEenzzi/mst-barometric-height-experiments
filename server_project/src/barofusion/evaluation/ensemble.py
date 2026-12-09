"""Source-fold ensemble utilities for strict cross-dataset evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


SOURCE_FOLD_ENSEMBLE_KIND = "advio_source_fold_ensemble"


@dataclass(frozen=True)
class EnsemblePrediction:
    """Gaussian moment-matched source-fold ensemble components in SI units."""

    mean_m: NDArray[np.float64]
    aleatoric_variance_m2: NDArray[np.float64]
    disagreement_variance_m2: NDArray[np.float64]
    total_variance_m2: NDArray[np.float64]
    member_count: int
    ensemble_kind: str = SOURCE_FOLD_ENSEMBLE_KIND


def source_fold_ensemble(
    means_m: ArrayLike,
    within_model_variances_m2: ArrayLike,
) -> EnsemblePrediction:
    """Moment-match folds along axis 0 using the law of total variance.

    This is an ensemble of five differently trained *source folds*, not a
    random-seed deep ensemble.  Variance inputs and outputs are in m².
    """

    means = np.asarray(means_m, dtype=np.float64)
    within = np.asarray(within_model_variances_m2, dtype=np.float64)
    if means.ndim < 1 or means.shape != within.shape:
        raise ValueError("means and variances must have equal [fold,...] shape")
    if means.shape[0] < 2:
        raise ValueError("a source-fold ensemble requires at least two folds")
    if not np.isfinite(means).all() or not np.isfinite(within).all():
        raise ValueError("ensemble inputs must be finite")
    if np.any(within <= 0):
        raise ValueError("within-model variances must be positive m^2")
    mean = means.mean(axis=0)
    aleatoric = within.mean(axis=0)
    disagreement = np.mean(np.square(means - mean), axis=0)
    total = aleatoric + disagreement
    return EnsemblePrediction(
        mean_m=mean,
        aleatoric_variance_m2=aleatoric,
        disagreement_variance_m2=disagreement,
        total_variance_m2=total,
        member_count=int(means.shape[0]),
    )

