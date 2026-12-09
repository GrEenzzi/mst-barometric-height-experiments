"""Sparse one-dimensional height factor graph at native pressure events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse


@dataclass(frozen=True)
class VarianceResult:
    raw_variance: np.ndarray
    calibrated_variance: np.ndarray
    clipped_variance: np.ndarray
    information_weight: np.ndarray
    clipped: np.ndarray
    clipping_reason: np.ndarray


@dataclass(frozen=True)
class HeightSystem:
    design: sparse.csr_matrix
    observation: np.ndarray
    variance: np.ndarray
    factor_type: np.ndarray
    event_index: np.ndarray


@dataclass(frozen=True)
class VIOInterpolation:
    height_m: np.ndarray
    interpolation_gap_s: np.ndarray
    valid: np.ndarray
    left_index: np.ndarray
    right_index: np.ndarray


def sanitize_variance(
    raw_variance: ArrayLike,
    *,
    calibration_scale: float = 1.0,
    floor_m2: float,
    ceiling_m2: float,
    anomaly_mask: ArrayLike | None = None,
    anomaly_floor_m2: float | None = None,
) -> VarianceResult:
    """Apply finite calibration and safety bounds without changing means."""

    raw = np.asarray(raw_variance, dtype=float).reshape(-1)
    if calibration_scale <= 0 or floor_m2 <= 0 or ceiling_m2 < floor_m2:
        raise ValueError("positive calibration and ordered positive variance bounds required")
    calibrated = raw * float(calibration_scale)
    invalid = ~np.isfinite(calibrated) | (calibrated <= 0)
    safe = calibrated.copy()
    safe[invalid] = ceiling_m2
    reason = np.full(len(raw), "", dtype=object)
    reason[invalid] = "nonfinite_or_nonpositive_to_ceiling"
    low = safe < floor_m2
    high = safe > ceiling_m2
    safe = np.clip(safe, floor_m2, ceiling_m2)
    reason[low & ~invalid] = "variance_floor"
    reason[high & ~invalid] = "variance_ceiling"
    if anomaly_mask is not None:
        anomaly = np.asarray(anomaly_mask, dtype=bool).reshape(-1)
        if len(anomaly) != len(raw):
            raise ValueError("anomaly mask length mismatch")
        required = float(anomaly_floor_m2 or floor_m2)
        if required > ceiling_m2:
            raise ValueError("anomaly floor exceeds variance ceiling")
        raised = anomaly & (safe < required)
        safe[raised] = required
        reason[raised] = "anomaly_variance_floor"
    clipped = invalid | low | high | (reason == "anomaly_variance_floor")
    return VarianceResult(
        raw_variance=raw,
        calibrated_variance=calibrated,
        clipped_variance=safe,
        information_weight=1.0 / safe,
        clipped=clipped,
        clipping_reason=reason,
    )


def interpolate_vio_at_events(
    event_timestamp_s: ArrayLike,
    vio_timestamp_s: ArrayLike,
    vio_height_m: ArrayLike,
    tracking_valid: ArrayLike,
    *,
    maximum_gap_s: float,
) -> VIOInterpolation:
    """Interpolate VIO only; no reference trajectory is accepted by this API."""

    event = np.asarray(event_timestamp_s, dtype=float).reshape(-1)
    timestamp = np.asarray(vio_timestamp_s, dtype=float).reshape(-1)
    height = np.asarray(vio_height_m, dtype=float).reshape(-1)
    tracking = np.asarray(tracking_valid, dtype=bool).reshape(-1)
    if len(timestamp) != len(height) or len(timestamp) != len(tracking):
        raise ValueError("VIO array length mismatch")
    if len(timestamp) < 2 or np.any(np.diff(timestamp) <= 0) or maximum_gap_s <= 0:
        raise ValueError("strictly increasing VIO timestamps and positive gap required")
    right = np.searchsorted(timestamp, event, side="left")
    right = np.clip(right, 1, len(timestamp) - 1)
    left = right - 1
    interval = timestamp[right] - timestamp[left]
    inside = (event >= timestamp[0]) & (event <= timestamp[-1])
    finite = np.isfinite(height[left]) & np.isfinite(height[right]) & np.isfinite(event)
    valid = inside & finite & tracking[left] & tracking[right] & (interval <= maximum_gap_s)
    alpha = np.divide(
        event - timestamp[left], interval,
        out=np.zeros_like(event), where=interval > 0,
    )
    interpolated = height[left] + alpha * (height[right] - height[left])
    interpolated[~valid] = np.nan
    return VIOInterpolation(interpolated, interval, valid, left, right)


def build_height_system(
    vio_delta_m: ArrayLike,
    vio_variance_m2: ArrayLike,
    *,
    initial_height_m: float,
    initial_variance_m2: float,
    barometer_delta_m: ArrayLike | None = None,
    barometer_variance_m2: ArrayLike | None = None,
    barometer_valid: ArrayLike | None = None,
) -> HeightSystem:
    """Construct prior and adjacent increment rows for z[k]-z[k-1]."""

    vio_delta = np.asarray(vio_delta_m, dtype=float).reshape(-1)
    vio_variance = np.asarray(vio_variance_m2, dtype=float).reshape(-1)
    if len(vio_delta) != len(vio_variance) or not len(vio_delta):
        raise ValueError("matching, nonempty VIO increments required")
    if initial_variance_m2 <= 0 or not np.isfinite(initial_height_m):
        raise ValueError("finite initial height and positive prior variance required")
    if np.any(~np.isfinite(vio_delta)) or np.any(~np.isfinite(vio_variance)) or np.any(vio_variance <= 0):
        raise ValueError("finite VIO increments and positive variances required")
    node_count = len(vio_delta) + 1
    rows: list[int] = [0]
    columns: list[int] = [0]
    values: list[float] = [1.0]
    observation = [float(initial_height_m)]
    variance = [float(initial_variance_m2)]
    factor_type = ["prior"]
    event_index = [0]
    row = 1
    for index, (delta, sigma2) in enumerate(zip(vio_delta, vio_variance, strict=True), start=1):
        rows.extend([row, row]); columns.extend([index - 1, index]); values.extend([-1.0, 1.0])
        observation.append(float(delta)); variance.append(float(sigma2))
        factor_type.append("vio"); event_index.append(index); row += 1
    if barometer_delta_m is not None or barometer_variance_m2 is not None:
        if barometer_delta_m is None or barometer_variance_m2 is None:
            raise ValueError("barometer means and variances must be supplied together")
        baro_delta = np.asarray(barometer_delta_m, dtype=float).reshape(-1)
        baro_variance = np.asarray(barometer_variance_m2, dtype=float).reshape(-1)
        if len(baro_delta) != len(vio_delta) or len(baro_variance) != len(vio_delta):
            raise ValueError("barometer factor length mismatch")
        if np.any(~np.isfinite(baro_delta)) or np.any(~np.isfinite(baro_variance)) or np.any(baro_variance <= 0):
            raise ValueError("finite barometer increments and positive variances required")
        valid = (
            np.ones(len(baro_delta), dtype=bool)
            if barometer_valid is None
            else np.asarray(barometer_valid, dtype=bool).reshape(-1)
        )
        if len(valid) != len(baro_delta):
            raise ValueError("barometer validity length mismatch")
        for index, (delta, sigma2, keep) in enumerate(zip(baro_delta, baro_variance, valid, strict=True), start=1):
            if not keep:
                continue
            rows.extend([row, row]); columns.extend([index - 1, index]); values.extend([-1.0, 1.0])
            observation.append(float(delta)); variance.append(float(sigma2))
            factor_type.append("barometer"); event_index.append(index); row += 1
    design = sparse.coo_matrix((values, (rows, columns)), shape=(row, node_count)).tocsr()
    return HeightSystem(
        design=design,
        observation=np.asarray(observation, dtype=float),
        variance=np.asarray(variance, dtype=float),
        factor_type=np.asarray(factor_type, dtype=object),
        event_index=np.asarray(event_index, dtype=int),
    )
