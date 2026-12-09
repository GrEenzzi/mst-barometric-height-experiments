from barofusion.datasets.audit.eligibility import IndependenceLevel
from barofusion.datasets.audit.reference_provenance import assess_reference_independence


def test_explicit_total_station_is_independent():
    result = assess_reference_independence(
        "Height was measured by a total station without barometer input",
        evidence_source="official annex",
    )
    assert result.independence is IndependenceLevel.CONFIRMED


def test_unknown_black_box_remains_unknown():
    result = assess_reference_independence("Ground truth provided", evidence_source="README")
    assert result.independence is IndependenceLevel.UNKNOWN


def test_pressure_derived_reference_is_rejected():
    result = assess_reference_independence(
        "barometric altitude from the pressure-derived trajectory",
        evidence_source="official notes",
    )
    assert result.independence is IndependenceLevel.NOT_INDEPENDENT
