import numpy as np
import pandas as pd
import pytest

from barofusion.preprocessing.normalization import (
    IMU_CHANNELS,
    assert_zero_shot_target_not_fit,
    fit_training_normalizer,
)


def frames(test_offset=1000.0):
    events = pd.DataFrame(
        {
            "sequence_id": ["train", "train", "test", "test"],
            "relative_log_pressure": [0.0, 2.0, test_offset, test_offset + 1],
            "pressure_derivative_pa_s": [1.0, 3.0, test_offset, test_offset + 1],
            "delta_t_s": [1.0, 2.0, test_offset, test_offset + 1],
        }
    )
    imu = pd.DataFrame({"sequence_id": ["train", "train", "test", "test"]})
    for index, channel in enumerate(IMU_CHANNELS):
        imu[channel] = [index, index + 2, test_offset, test_offset + 1]
    return events, imu


def test_normalizer_reads_training_groups_only():
    events, imu = frames()
    state = fit_training_normalizer(
        events, imu, train_groups=["train"], group_column="sequence_id"
    )
    assert state.train_groups == ("train",)
    assert state.statistics["relative_log_pressure"].mean == pytest.approx(1.0)
    assert state.statistics["delta_t_s"].mean == pytest.approx(1.5)
    assert not state.uses_absolute_pressure_statistic
    assert state.fit_event_row_count == 2
    assert state.fit_imu_row_count == 2


def test_changing_validation_or_test_rows_cannot_change_state():
    events_a, imu_a = frames(test_offset=1000.0)
    events_b, imu_b = frames(test_offset=-9999.0)
    first = fit_training_normalizer(events_a, imu_a, train_groups=["train"])
    second = fit_training_normalizer(events_b, imu_b, train_groups=["train"])
    assert first.state_hash == second.state_hash
    assert first.to_dict() == second.to_dict()


def test_zero_shot_target_cannot_enter_fit_groups():
    events, imu = frames()
    state = fit_training_normalizer(events, imu, train_groups=["train"])
    assert_zero_shot_target_not_fit(state, ["perfloc-target"])
    with pytest.raises(ValueError, match="target groups"):
        assert_zero_shot_target_not_fit(state, ["train"])


def test_masked_imu_normalization_keeps_missing_values_zero():
    events, imu = frames()
    state = fit_training_normalizer(events, imu, train_groups=["train"])
    values = np.ones((2, 6), dtype=np.float32)
    mask = np.ones_like(values, dtype=bool)
    mask[0, 0] = False
    normalized = state.normalize_imu(values, mask)
    assert normalized[0, 0] == 0.0
    assert np.isfinite(normalized).all()
