import numpy as np
import pytest

from barofusion.physics.calibration import (
    apply_frozen_to_test,
    fit_scale_only,
    fit_scale_plus_drift,
)


def test_scale_only_recovers_positive_training_scale():
    physical = np.array([-2.0, -1.0, 1.0, 2.0])
    reference = 1.25 * physical
    fit = fit_scale_only(physical, reference, train_groups=["train-a"])
    assert fit.scale_a == pytest.approx(1.25)
    assert fit.drift_b_mps == 0.0
    assert fit.scale_a > 0


def test_scale_plus_drift_recovers_training_parameters():
    physical = np.array([-2.0, -1.0, 1.0, 2.0, 3.0])
    duration = np.array([1.0, 2.0, 1.5, 3.0, 2.5])
    reference = 1.1 * physical - 0.03 * duration
    fit = fit_scale_plus_drift(
        physical, reference, duration, train_groups=["train-a", "train-b"]
    )
    assert fit.scale_a == pytest.approx(1.1, abs=1e-8)
    assert fit.drift_b_mps == pytest.approx(-0.03, abs=1e-8)


def test_scale_constraint_prevents_negative_scale():
    fit = fit_scale_only([1.0, 2.0], [-1.0, -2.0], train_groups=["train"])
    assert fit.scale_a > 0
