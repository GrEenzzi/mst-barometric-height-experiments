"""Raw pressure-event statistics that preserve source values and timestamps."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def pressure_statistics(
    timestamps: Iterable[float],
    values: Iterable[float],
    *,
    raw_unit: str,
    canonical_scale_to_pa: float,
) -> dict[str, float | int | bool | str]:
    time = np.asarray(list(timestamps), dtype=np.float64)
    raw = np.asarray(list(values), dtype=np.float64)
    if time.ndim != 1 or raw.ndim != 1 or len(time) != len(raw) or len(time) < 2:
        raise ValueError("Pressure values require matching native timestamps")
    finite = np.isfinite(time) & np.isfinite(raw)
    delta = np.diff(time)
    positive = delta[delta > 0]
    duration = float(time[-1] - time[0])
    median_dt = float(np.median(positive)) if len(positive) else math.nan
    rates = 1.0 / positive if len(positive) else np.asarray([], dtype=float)
    pa = raw * canonical_scale_to_pa
    rounded, counts = np.unique(raw[np.isfinite(raw)], return_counts=True)
    constant_ratio = float(counts.max() / len(raw)) if len(rounded) else math.nan
    median = float(np.nanmedian(pa))
    mad = float(np.nanmedian(np.abs(pa - median)))
    outliers = int(np.count_nonzero(np.abs(pa - median) > max(10.0 * mad, 5000.0)))
    return {
        "pressure_field_name": "PRES",
        "timestamp_field_name": "native_timestamp",
        "pressure_raw_unit": raw_unit,
        "pressure_canonical_unit": "Pa",
        "sample_count": int(len(raw)),
        "start_timestamp": float(time[0]),
        "end_timestamp": float(time[-1]),
        "duration_s": duration,
        "median_event_rate_hz": float(np.median(rates)) if len(rates) else math.nan,
        "mean_event_rate_hz": float((len(raw) - 1) / duration) if duration > 0 else math.nan,
        "event_rate_p05_hz": float(np.percentile(rates, 5)) if len(rates) else math.nan,
        "event_rate_p95_hz": float(np.percentile(rates, 95)) if len(rates) else math.nan,
        "median_delta_t_s": median_dt,
        "max_delta_t_s": float(positive.max()) if len(positive) else math.nan,
        "duplicate_timestamps": int(np.count_nonzero(delta == 0)),
        "backward_timestamps": int(np.count_nonzero(delta < 0)),
        "missing_values": int(np.count_nonzero(~finite)),
        "constant_value_ratio": constant_ratio,
        "outlier_count": outliers,
        "raw_values_preserved": True,
        "native_event_evidence": "source rows retain one timestamp per pressure event",
    }
