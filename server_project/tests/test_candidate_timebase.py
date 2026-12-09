import pytest

from barofusion.datasets.audit.timebase_audit import assess_timebase


def test_same_log_timestamp_is_compatible():
    assert assess_timebase("same_log_common_timestamp", "official frame definition").compatible


def test_unknown_mapping_is_not_compatible():
    assert assess_timebase(None).compatible is None


def test_target_informed_alignment_is_forbidden():
    with pytest.raises(ValueError, match="Forbidden"):
        assess_timebase("pressure_z_cross_correlation")
