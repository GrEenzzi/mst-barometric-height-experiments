import inspect

import numpy as np
import pytest

from barofusion.physics.calibration import (
    apply_frozen_to_test,
    fit_scale_only,
    fit_scale_plus_drift,
)


def test_test_labels_are_not_an_apply_argument():
    assert "test_reference" not in inspect.signature(apply_frozen_to_test).parameters
    assert "reference" not in inspect.signature(apply_frozen_to_test).parameters


@pytest.mark.parametrize("fit_function", [fit_scale_only, fit_scale_plus_drift])
def test_frozen_parameters_depend_only_on_training_labels(fit_function):
    train_x = np.array([1.0, 2.0, 3.0])
    train_y = np.array([1.2, 2.4, 3.6])
    duration = np.array([1.0, 1.0, 1.0])
    if fit_function is fit_scale_only:
        frozen = fit_function(train_x, train_y, train_groups=["sequence-train"])
    else:
        frozen = fit_function(
            train_x, train_y, duration, train_groups=["sequence-train"]
        )
    before = frozen.to_dict()
    first = apply_frozen_to_test(
        frozen, [4.0], [1.0], test_groups=["sequence-test"]
    )
    unrelated_test_labels = np.array([-99999.0])
    second = apply_frozen_to_test(
        frozen, [4.0], [1.0], test_groups=["sequence-test"]
    )
    assert unrelated_test_labels.item() == -99999.0
    assert frozen.to_dict() == before
    assert np.array_equal(first, second)


def test_group_overlap_is_rejected():
    frozen = fit_scale_only([1.0], [1.0], train_groups=["same-sequence"])
    with pytest.raises(ValueError, match="leakage"):
        apply_frozen_to_test(
            frozen, [1.0], [1.0], test_groups=["same-sequence"]
        )
