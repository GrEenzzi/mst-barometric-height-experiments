"""Timestamp normalization that preserves every raw clock and local origin."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def relative_seconds(
    raw_timestamps: Sequence[int | float],
    *,
    origin: int | float,
    raw_units_per_second: float,
) -> np.ndarray:
    """Convert a raw clock to local seconds without estimating an alignment."""

    values = np.asarray(raw_timestamps)
    if np.issubdtype(values.dtype, np.integer) and isinstance(origin, int):
        offsets = values.astype(np.int64) - np.int64(origin)
        return offsets.astype(np.float64) / float(raw_units_per_second)
    return (values.astype(np.float64) - float(origin)) / float(
        raw_units_per_second
    )


def native_dt_seconds(timestamps_s: Sequence[float]) -> np.ndarray:
    """Return per-row native delta time with NaN for the first sample."""

    values = np.asarray(timestamps_s, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    if len(values) > 1:
        result[1:] = np.diff(values)
    return result


def stable_time_order(timestamps: Sequence[float]) -> np.ndarray:
    """Return a stable merge order while retaining source row indices."""

    values = np.asarray(timestamps, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Cannot order non-finite timestamps")
    return np.argsort(values, kind="stable")


def require_monotonic(
    timestamps: Sequence[float], *, allow_duplicates: bool = True
) -> None:
    """Reject timestamp rollback; optionally reject duplicates."""

    values = np.asarray(timestamps, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Timestamp sequence contains NaN or infinity")
    differences = np.diff(values)
    if np.any(differences < 0):
        raise ValueError("Timestamp sequence contains rollback")
    if not allow_duplicates and np.any(differences == 0):
        raise ValueError("Timestamp sequence contains duplicates")
