"""Two-level sequence/seed bootstrap used only as Phase 11 sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def hierarchical_paired_bootstrap(
    frame: pd.DataFrame,
    *,
    sequence_column: str,
    seed_column: str,
    baseline_column: str,
    candidate_column: str,
    repetitions: int = 10_000,
    seed: int = 1_100_314,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Resample sequences, then paired seeds inside every sampled sequence."""

    required = {sequence_column, seed_column, baseline_column, candidate_column}
    if not required.issubset(frame.columns):
        raise ValueError(f"missing columns: {sorted(required - set(frame.columns))}")
    grouped = {
        str(sequence): group.sort_values(seed_column)
        for sequence, group in frame.groupby(sequence_column)
    }
    if not grouped:
        raise ValueError("no sequence groups")
    sequences = np.asarray(sorted(grouped), dtype=object)
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        sampled_sequences = rng.choice(sequences, size=len(sequences), replace=True)
        sequence_means = []
        for sequence in sampled_sequences:
            group = grouped[str(sequence)]
            indexes = rng.integers(0, len(group), size=len(group))
            difference = (
                group[candidate_column].to_numpy(float)
                - group[baseline_column].to_numpy(float)
            )
            sequence_means.append(float(difference[indexes].mean()))
        estimates[repetition] = float(np.mean(sequence_means))
    tail = (1.0 - confidence) / 2.0
    return {
        "sequence_count": len(sequences),
        "repetitions": repetitions,
        "bootstrap_seed": seed,
        "mean_difference": float(estimates.mean()),
        "ci_low": float(np.quantile(estimates, tail)),
        "ci_high": float(np.quantile(estimates, 1.0 - tail)),
    }
