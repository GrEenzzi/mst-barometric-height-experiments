from barofusion.datasets.audit.vertical_reference_audit import barometer_altitude_is_reference


def test_barometer_derived_altitude_is_not_reference():
    assert not barometer_altitude_is_reference("barometric altitude")
    assert not barometer_altitude_is_reference("pressure-derived height")
