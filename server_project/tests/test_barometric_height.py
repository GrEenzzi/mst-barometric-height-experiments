import numpy as np
import pytest

from barofusion.physics.barometric_height import (
    advio_vendor_delta_height,
    hypsometric_delta_height,
    pressure_to_pa,
    standard_atmosphere_delta_height,
)
from barofusion.physics.filters import filter_pressure


def test_pressure_drop_is_positive_upward():
    assert hypsometric_delta_height(101_000.0, 100_900.0) > 0


def test_pressure_rise_is_negative_downward():
    assert hypsometric_delta_height(100_900.0, 101_000.0) < 0


def test_pa_hpa_kpa_conversions_give_same_height():
    pa = pressure_to_pa([100_000.0, 99_900.0], "Pa")
    hpa = pressure_to_pa([1000.0, 999.0], "hPa")
    kpa = pressure_to_pa([100.0, 99.9], "kPa")
    assert np.allclose(pa, hpa)
    assert np.allclose(pa, kpa)
    values = [
        hypsometric_delta_height(unit[0], unit[1]) for unit in (pa, hpa, kpa)
    ]
    assert np.allclose(values, values[0])


def test_same_pressure_ratio_is_reference_pressure_invariant():
    first = hypsometric_delta_height(100_000.0, 99_000.0)
    second = hypsometric_delta_height(90_000.0, 89_100.0)
    assert first == pytest.approx(second)


def test_standard_atmosphere_has_correct_direction():
    assert standard_atmosphere_delta_height(101_000.0, 100_900.0) > 0
    assert standard_atmosphere_delta_height(100_900.0, 101_000.0) < 0


def test_filters_preserve_native_sample_count_and_are_causal():
    timestamps = np.array([0.0, 1.0, 2.0, 4.0])
    pressure = np.array([100.0, 90.0, 80.0, 70.0])
    mean = filter_pressure(timestamps, pressure, method="moving_average", window_s=2.0)
    median = filter_pressure(timestamps, pressure, method="median", window_s=2.0)
    assert len(mean) == len(pressure) == len(median)
    assert mean[1] == pytest.approx(95.0)
    assert median[1] == pytest.approx(95.0)
    changed_future = pressure.copy()
    changed_future[-1] = 50.0
    causal = filter_pressure(
        timestamps, changed_future, method="moving_average", window_s=2.0
    )
    assert np.allclose(mean[:-1], causal[:-1])


def test_vendor_altitude_is_advio_only():
    assert advio_vendor_delta_height([0.0, 2.0], [0], [1]).item() == 2.0
    with pytest.raises(ValueError, match="ADVIO-only"):
        advio_vendor_delta_height(
            [0.0, 2.0], [0], [1], dataset_id="PerfLoc"
        )
