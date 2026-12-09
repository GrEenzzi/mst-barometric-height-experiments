"""Sequence-level paired statistics for the frozen Phase 11 protocol."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class PairedResult:
    sample_count: int
    mean_difference: float
    median_difference: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    wilcoxon_statistic: float
    wilcoxon_pvalue: float
    rank_biserial: float
    improved_count: int
    equal_count: int
    worse_count: int


def _paired_arrays(
    baseline: Iterable[float], candidate: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    base = np.asarray(list(baseline), dtype=float)
    cand = np.asarray(list(candidate), dtype=float)
    if base.shape != cand.shape or base.ndim != 1:
        raise ValueError("paired inputs must be one-dimensional with equal shape")
    valid = np.isfinite(base) & np.isfinite(cand)
    if not np.any(valid):
        raise ValueError("no finite paired observations")
    return base[valid], cand[valid]


def paired_bootstrap_ci(
    baseline: Iterable[float],
    candidate: Iterable[float],
    *,
    repetitions: int = 10_000,
    seed: int = 1_100_314,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap the sequence mean of candidate minus baseline."""

    base, cand = _paired_arrays(baseline, candidate)
    if repetitions <= 0 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap settings")
    difference = cand - base
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(difference), size=(repetitions, len(difference)))
    draws = difference[indexes].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))


def rank_biserial_paired(difference: Iterable[float]) -> float:
    """Matched-pairs rank-biserial effect for candidate minus baseline.

    Negative values mean that the candidate error is lower (better).
    """

    values = np.asarray(list(difference), dtype=float)
    values = values[np.isfinite(values) & (values != 0)]
    if not len(values):
        return 0.0
    ranks = np.empty(len(values), dtype=float)
    order = np.argsort(np.abs(values), kind="mergesort")
    sorted_abs = np.abs(values)[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_abs[end] == sorted_abs[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive = float(ranks[values > 0].sum())
    negative = float(ranks[values < 0].sum())
    total = positive + negative
    return (positive - negative) / total if total else 0.0


def paired_sequence_statistics(
    baseline: Iterable[float],
    candidate: Iterable[float],
    *,
    repetitions: int = 10_000,
    seed: int = 1_100_314,
    equality_tolerance: float = 1e-12,
) -> PairedResult:
    base, cand = _paired_arrays(baseline, candidate)
    difference = cand - base
    low, high = paired_bootstrap_ci(
        base, cand, repetitions=repetitions, seed=seed
    )
    nonzero = difference[np.abs(difference) > equality_tolerance]
    if len(nonzero):
        test = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        statistic, pvalue = float(test.statistic), float(test.pvalue)
    else:
        statistic, pvalue = 0.0, 1.0
    return PairedResult(
        sample_count=len(difference),
        mean_difference=float(difference.mean()),
        median_difference=float(np.median(difference)),
        bootstrap_ci_low=low,
        bootstrap_ci_high=high,
        wilcoxon_statistic=statistic,
        wilcoxon_pvalue=pvalue,
        rank_biserial=rank_biserial_paired(difference),
        improved_count=int(np.sum(difference < -equality_tolerance)),
        equal_count=int(np.sum(np.abs(difference) <= equality_tolerance)),
        worse_count=int(np.sum(difference > equality_tolerance)),
    )


def holm_adjust(pvalues: Iterable[float]) -> np.ndarray:
    """Holm step-down family-wise adjusted p-values in original order."""

    values = np.asarray(list(pvalues), dtype=float)
    if values.ndim != 1 or np.any((values < 0) | (values > 1) | ~np.isfinite(values)):
        raise ValueError("p-values must be finite in [0, 1]")
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate(
        np.minimum(1.0, (len(values) - np.arange(len(values))) * ranked)
    )
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted


def aggregate_learned_seeds(
    frame,
    *,
    sequence_column: str = "sequence_id",
    method_column: str = "method",
    seed_column: str = "seed",
    value_columns: tuple[str, ...] = ("vertical_ate_m",),
):
    """Average learned runs over seeds within each sequence before inference."""

    missing = {sequence_column, method_column, seed_column, *value_columns} - set(frame)
    if missing:
        raise ValueError(f"missing aggregation columns: {sorted(missing)}")
    return (
        frame.groupby([sequence_column, method_column], as_index=False)[list(value_columns)]
        .mean()
        .sort_values([method_column, sequence_column])
        .reset_index(drop=True)
    )

