from barofusion.datasets.audit.candidate_scoring import score_candidate
from barofusion.datasets.audit.eligibility import EligibilityDecision

from test_candidate_hard_gates import evidence


def test_score_does_not_override_hard_gate():
    failed = evidence(metric_vertical_reference=False, independent_runs=99)
    score = score_candidate(failed, EligibilityDecision.NOT_ELIGIBLE)
    assert score.hard_gate == "Not Eligible"
    assert score.total < 100


def test_full_candidate_ranks_above_missing_reference():
    full = score_candidate(evidence(), EligibilityDecision.FULL)
    failed = score_candidate(
        evidence(metric_vertical_reference=False), EligibilityDecision.NOT_ELIGIBLE
    )
    assert full.total > failed.total
