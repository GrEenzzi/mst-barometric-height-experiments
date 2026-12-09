"""Deterministic upward-positive barometric relative-height baselines."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

DRY_AIR_GAS_CONSTANT_J_KG_K = 287.05
STANDARD_GRAVITY_M_S2 = 9.80665
DEFAULT_TEMPERATURE_K = 288.15
SEA_LEVEL_PRESSURE_PA = 101_325.0
ISA_LAPSE_RATE_K_M = 0.0065
ISA_TROPOSPHERE_MAX_HEIGHT_M = 11_000.0


def _positive_pressure(values: ArrayLike) -> NDArray[np.float64]:
    pressure = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(pressure)) or np.any(pressure <= 0):
        raise ValueError("pressure must be finite and strictly positive")
    return pressure


def pressure_to_pa(values: ArrayLike, unit: str) -> NDArray[np.float64]:
    """Convert Pa, hPa, or kPa to Pa without guessing a unit."""

    factors = {"pa": 1.0, "hpa": 100.0, "kpa": 1000.0}
    key = unit.strip().lower()
    if key not in factors:
        raise ValueError(f"unsupported pressure unit: {unit!r}")
    return _positive_pressure(values) * factors[key]


def hypsometric_delta_height(
    pressure_start_pa: ArrayLike,
    pressure_end_pa: ArrayLike,
    *,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
    gas_constant: float = DRY_AIR_GAS_CONSTANT_J_KG_K,
    gravity: float = STANDARD_GRAVITY_M_S2,
) -> NDArray[np.float64]:
    """Return -(R_d*T/g)*ln(p_end/p_start) in metres."""

    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("temperature_k must be finite and positive")
    if gas_constant <= 0 or gravity <= 0:
        raise ValueError("gas_constant and gravity must be positive")
    p0 = _positive_pressure(pressure_start_pa)
    p1 = _positive_pressure(pressure_end_pa)
    return -(gas_constant * temperature_k / gravity) * np.log(p1 / p0)


def standard_atmosphere_altitude(
    pressure_pa: ArrayLike,
    *,
    sea_level_pressure_pa: float = SEA_LEVEL_PRESSURE_PA,
    sea_level_temperature_k: float = DEFAULT_TEMPERATURE_K,
    lapse_rate_k_m: float = ISA_LAPSE_RATE_K_M,
    gas_constant: float = DRY_AIR_GAS_CONSTANT_J_KG_K,
    gravity: float = STANDARD_GRAVITY_M_S2,
) -> NDArray[np.float64]:
    """Return ISA tropospheric altitude (nominally 0--11 km)."""

    pressure = _positive_pressure(pressure_pa)
    if sea_level_pressure_pa <= 0 or sea_level_temperature_k <= 0:
        raise ValueError("sea-level constants must be positive")
    if lapse_rate_k_m <= 0 or gas_constant <= 0 or gravity <= 0:
        raise ValueError("physical constants must be positive")
    exponent = gas_constant * lapse_rate_k_m / gravity
    return (sea_level_temperature_k / lapse_rate_k_m) * (
        1.0 - (pressure / sea_level_pressure_pa) ** exponent
    )


def standard_atmosphere_delta_height(
    pressure_start_pa: ArrayLike,
    pressure_end_pa: ArrayLike,
    **kwargs: float,
) -> NDArray[np.float64]:
    """Return upward-positive ISA altitude difference in metres."""

    return standard_atmosphere_altitude(
        pressure_end_pa, **kwargs
    ) - standard_atmosphere_altitude(pressure_start_pa, **kwargs)


def relative_height_series(
    pressure_pa: ArrayLike,
    *,
    model: str = "hypsometric",
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> NDArray[np.float64]:
    """Compute height relative to the first native pressure sample."""

    pressure = _positive_pressure(pressure_pa)
    if pressure.size == 0:
        return pressure.copy()
    first = np.full_like(pressure, pressure[0])
    if model == "hypsometric":
        return hypsometric_delta_height(first, pressure, temperature_k=temperature_k)
    if model == "standard_atmosphere":
        return standard_atmosphere_delta_height(first, pressure)
    raise ValueError(f"unknown model: {model}")


def advio_vendor_delta_height(
    vendor_altitude_m: Iterable[float],
    start_index: ArrayLike,
    end_index: ArrayLike,
    *,
    dataset_id: str = "ADVIO",
) -> NDArray[np.float64]:
    """Difference ADVIO vendor relative altitude at two native events."""

    if dataset_id.upper() != "ADVIO":
        raise ValueError("vendor relative altitude baseline is ADVIO-only")
    altitude = np.asarray(list(vendor_altitude_m), dtype=np.float64)
    if np.any(~np.isfinite(altitude)):
        raise ValueError("vendor altitude must be finite")
    return altitude[np.asarray(end_index, dtype=int)] - altitude[
        np.asarray(start_index, dtype=int)
    ]
