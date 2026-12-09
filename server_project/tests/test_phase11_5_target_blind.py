from __future__ import annotations

import pytest

from barofusion.evaluation.external_replication import assert_target_blind_columns


def test_target_blind_audit_accepts_sensor_and_prediction_columns():
    assert_target_blind_columns(
        ["pressure_pa", "delta_t_s", "predicted_residual_per_second", "ood_score"]
    )


@pytest.mark.parametrize(
    "label", ["z_m", "elevation_m", "floor_height_m", "delta_height_m", "target_error"]
)
def test_target_blind_audit_rejects_height_and_error_labels(label):
    with pytest.raises(ValueError, match="forbidden labels"):
        assert_target_blind_columns(["pressure_pa", label])

