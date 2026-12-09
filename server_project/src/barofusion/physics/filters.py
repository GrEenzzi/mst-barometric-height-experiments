"""Predefined causal filters evaluated only at native pressure timestamps."""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate(
    timestamp_s: ArrayLike, pressure_pa: ArrayLike, window_s: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    time = np.asarray(timestamp_s, dtype=np.float64)
    pressure = np.asarray(pressure_pa, dtype=np.float64)
    if time.ndim != 1 or pressure.ndim != 1 or time.shape != pressure.shape:
        raise ValueError("timestamp and pressure must be equal-length vectors")
    if np.any(~np.isfinite(time)) or np.any(~np.isfinite(pressure)):
        raise ValueError("timestamp and pressure must be finite")
    if np.any(pressure <= 0):
        raise ValueError("pressure must be positive")
    if len(time) > 1 and np.any(np.diff(time) < 0):
        raise ValueError("timestamps must be monotonic")
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be finite and positive")
    return time, pressure


def causal_moving_average(
    timestamp_s: ArrayLike, pressure_pa: ArrayLike, *, window_s: float
) -> NDArray[np.float64]:
    """Trailing time-window mean; sample count and timestamps are unchanged."""

    time, pressure = _validate(timestamp_s, pressure_pa, window_s)
    result = np.empty_like(pressure)
    left = 0
    running_sum = 0.0
    for right in range(len(pressure)):
        running_sum += pressure[right]
        lower = time[right] - window_s
        while left < right and time[left] < lower:
            running_sum -= pressure[left]
            left += 1
        result[right] = running_sum / (right - left + 1)
    return result


def causal_median_filter(
    timestamp_s: ArrayLike, pressure_pa: ArrayLike, *, window_s: float
) -> NDArray[np.float64]:
    """Trailing time-window median; raw values remain untouched."""

    time, pressure = _validate(timestamp_s, pressure_pa, window_s)
    result = np.empty_like(pressure)
    window: deque[tuple[float, float]] = deque()
    for index, (stamp, value) in enumerate(zip(time, pressure, strict=True)):
        window.append((stamp, value))
        lower = stamp - window_s
        while len(window) > 1 and window[0][0] < lower:
            window.popleft()
        result[index] = np.median([item[1] for item in window])
    return result


def filter_pressure(
    timestamp_s: ArrayLike,
    pressure_pa: ArrayLike,
    *,
    method: str,
    window_s: float = 2.0,
) -> NDArray[np.float64]:
    """Apply a named causal native-rate filter."""

    if method == "raw":
        _, pressure = _validate(timestamp_s, pressure_pa, window_s)
        return pressure.copy()
    if method == "moving_average":
        return causal_moving_average(timestamp_s, pressure_pa, window_s=window_s)
    if method == "median":
        return causal_median_filter(timestamp_s, pressure_pa, window_s=window_s)
    raise ValueError(f"unsupported pressure filter: {method}")
