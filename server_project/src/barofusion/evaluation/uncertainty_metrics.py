"""Deterministic probabilistic regression metrics for Phase 7."""

from __future__ import annotations

from math import erf, pi, sqrt
from typing import Iterable

import numpy as np


def _arrays(
    errors_m: Iterable[float], variance_m2: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    error = np.asarray(errors_m, dtype=float)
    variance = np.asarray(variance_m2, dtype=float)
    if error.shape != variance.shape:
        raise ValueError("error and variance shapes must match")
    valid = np.isfinite(error) & np.isfinite(variance) & (variance > 0)
    if not np.any(valid):
        raise ValueError("no finite errors with positive variance")
    return error[valid], variance[valid]


def gaussian_nll(errors_m: Iterable[float], variance_m2: Iterable[float]) -> float:
    error, variance = _arrays(errors_m, variance_m2)
    return float(np.mean(0.5 * (np.log(2.0 * pi * variance) + error**2 / variance)))


def gaussian_crps(errors_m: Iterable[float], variance_m2: Iterable[float]) -> float:
    error, variance = _arrays(errors_m, variance_m2)
    sigma = np.sqrt(variance)
    z = error / sigma
    phi = np.exp(-0.5 * z**2) / sqrt(2.0 * pi)
    cdf = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    crps = sigma * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / sqrt(pi))
    return float(np.mean(crps))


def empirical_coverage(
    errors_m: Iterable[float], variance_m2: Iterable[float], z_value: float
) -> tuple[float, float]:
    error, variance = _arrays(errors_m, variance_m2)
    width = 2.0 * float(z_value) * np.sqrt(variance)
    coverage = np.abs(error) <= float(z_value) * np.sqrt(variance)
    return float(np.mean(coverage)), float(np.mean(width))


def expected_normalized_calibration_error(
    errors_m: Iterable[float],
    variance_m2: Iterable[float],
    *,
    bins: int = 10,
) -> float:
    error, variance = _arrays(errors_m, variance_m2)
    sigma = np.sqrt(variance)
    order = np.argsort(sigma)
    chunks = np.array_split(order, min(int(bins), len(order)))
    terms = []
    for chunk in chunks:
        if not len(chunk):
            continue
        rmse = float(np.sqrt(np.mean(error[chunk] ** 2)))
        rms_sigma = float(np.sqrt(np.mean(variance[chunk])))
        terms.append(len(chunk) / len(error) * abs(rmse - rms_sigma) / max(rms_sigma, 1e-12))
    return float(np.sum(terms))


def spearman_error_uncertainty(
    errors_m: Iterable[float], variance_m2: Iterable[float]
) -> float:
    error, variance = _arrays(errors_m, variance_m2)
    if len(error) < 2 or np.all(variance == variance[0]):
        return 0.0
    from scipy.stats import spearmanr

    value = float(spearmanr(np.abs(error), np.sqrt(variance)).statistic)
    return 0.0 if not np.isfinite(value) else value


def high_error_scores(
    errors_m: Iterable[float],
    variance_m2: Iterable[float],
    *,
    threshold_m: float,
) -> tuple[float, float]:
    error, variance = _arrays(errors_m, variance_m2)
    labels = np.abs(error) >= float(threshold_m)
    if labels.all() or not labels.any():
        return float("nan"), float("nan")
    from sklearn.metrics import average_precision_score, roc_auc_score

    score = np.sqrt(variance)
    return float(roc_auc_score(labels, score)), float(average_precision_score(labels, score))


def uncertainty_metric_row(
    errors_m: Iterable[float],
    variance_m2: Iterable[float],
    *,
    high_error_threshold_m: float,
) -> dict[str, float | int]:
    error, variance = _arrays(errors_m, variance_m2)
    coverage68, width68 = empirical_coverage(error, variance, 1.0)
    coverage95, width95 = empirical_coverage(error, variance, 1.959963984540054)
    auroc, auprc = high_error_scores(
        error, variance, threshold_m=high_error_threshold_m
    )
    return {
        "sample_count": int(len(error)),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "signed_bias_m": float(np.mean(error)),
        "p90_absolute_error_m": float(np.quantile(np.abs(error), 0.90)),
        "p95_absolute_error_m": float(np.quantile(np.abs(error), 0.95)),
        "gaussian_nll": gaussian_nll(error, variance),
        "crps_m": gaussian_crps(error, variance),
        "coverage_68": coverage68,
        "coverage_95": coverage95,
        "interval_width_68_m": width68,
        "interval_width_95_m": width95,
        "coverage_calibration_error": abs(coverage68 - 0.6827) + abs(coverage95 - 0.95),
        "ence": expected_normalized_calibration_error(error, variance),
        "error_uncertainty_spearman": spearman_error_uncertainty(error, variance),
        "high_error_auroc": auroc,
        "high_error_auprc": auprc,
    }


def risk_coverage_curve(
    errors_m: Iterable[float],
    variance_m2: Iterable[float],
    *,
    rejection_fractions: Iterable[float] = (0.0, 0.05, 0.10, 0.20),
) -> list[dict[str, float | int]]:
    error, variance = _arrays(errors_m, variance_m2)
    order = np.argsort(variance)
    rows = []
    for rejected in rejection_fractions:
        keep = max(1, int(np.floor(len(order) * (1.0 - float(rejected)))))
        selected = order[:keep]
        rows.append(
            {
                "rejected_fraction": float(rejected),
                "coverage_fraction": float(keep / len(order)),
                "retained_count": int(keep),
                "retained_rmse_m": float(np.sqrt(np.mean(error[selected] ** 2))),
                "retained_mae_m": float(np.mean(np.abs(error[selected]))),
            }
        )
    return rows


def sparsification_error(
    errors_m: Iterable[float], variance_m2: Iterable[float]
) -> float:
    error, variance = _arrays(errors_m, variance_m2)
    fractions = np.linspace(0.0, 0.9, 19)
    predicted_order = np.argsort(variance)
    oracle_order = np.argsort(np.abs(error))
    gaps = []
    for rejected in fractions:
        keep = max(1, int(np.floor(len(error) * (1.0 - rejected))))
        predicted_rmse = np.sqrt(np.mean(error[predicted_order[:keep]] ** 2))
        oracle_rmse = np.sqrt(np.mean(error[oracle_order[:keep]] ** 2))
        gaps.append(predicted_rmse - oracle_rmse)
    return float(np.trapezoid(gaps, fractions))
