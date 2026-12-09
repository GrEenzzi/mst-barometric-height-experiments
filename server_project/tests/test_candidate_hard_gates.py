from barofusion.datasets.audit.eligibility import (
    CandidateEvidence,
    EligibilityDecision,
    IndependenceLevel,
    evaluate_eligibility,
)


def evidence(**overrides):
    values = dict(
        dataset_id="candidate",
        raw_pressure=True,
        raw_pressure_timestamp=True,
        pressure_unit_known=True,
        native_event_stream=True,
        metric_vertical_reference=True,
        reference_independence=IndependenceLevel.CONFIRMED,
        timebase_compatible=True,
        independent_runs=3,
        nonoverlap_nonzero_intervals=20,
        independent_scenes=2,
        event_rate_analyzable=True,
        license_allows_research=True,
        cross_floor_motion=True,
    )
    values.update(overrides)
    return CandidateEvidence(**values)


def test_full_gate_requires_every_core_condition():
    assert evaluate_eligibility(evidence()).decision is EligibilityDecision.FULL
    assert (
        evaluate_eligibility(evidence(metric_vertical_reference=False)).decision
        is EligibilityDecision.NOT_ELIGIBLE
    )


def test_metadata_unknown_is_never_full():
    result = evaluate_eligibility(evidence(timebase_compatible=None))
    assert result.decision is EligibilityDecision.METADATA_INSUFFICIENT


def test_pressure_timestamp_is_a_hard_gate():
    result = evaluate_eligibility(evidence(raw_pressure_timestamp=False))
    assert result.decision is EligibilityDecision.NOT_ELIGIBLE


def test_unknown_reference_independence_is_never_full():
    result = evaluate_eligibility(
        evidence(reference_independence=IndependenceLevel.UNKNOWN)
    )
    assert result.decision is EligibilityDecision.METADATA_INSUFFICIENT
