import pytest

from barofusion.datasets.audit.vertical_reference_audit import (
    floor_or_activity_to_height,
    has_metric_vertical_field,
    indoor_phone_gnss_is_reference,
    posi_frame_is_ground_truth,
)


def test_floor_id_is_not_metric_z():
    assert not has_metric_vertical_field(["timestamp", "floor_id", "building_id"])
    with pytest.raises(ValueError, match="cannot be converted"):
        floor_or_activity_to_height(3)


def test_stair_label_is_not_metric_z():
    assert not has_metric_vertical_field(["timestamp", "stairs_up", "activity"])


def test_indoor_phone_gnss_altitude_is_not_automatic_ground_truth():
    assert not indoor_phone_gnss_is_reference("deep indoor smartphone GNSS altitude")


def test_posi_frame_is_not_automatic_ground_truth():
    assert not posi_frame_is_ground_truth("POSI", documented_as_device_output=True)
