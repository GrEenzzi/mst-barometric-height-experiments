"""Transparent candidate score that never overrides hard gates."""

from __future__ import annotations

from dataclasses import dataclass

from .eligibility import CandidateEvidence, EligibilityDecision, IndependenceLevel


@dataclass(frozen=True)
class CandidateScore:
    dataset_id: str
    total: int
    components: dict[str, int]
    hard_gate: str


def score_candidate(evidence: CandidateEvidence, decision: EligibilityDecision) -> CandidateScore:
    components = {
        "raw_pressure_timestamp": 15 if evidence.raw_pressure and evidence.raw_pressure_timestamp else 0,
        "metric_vertical_reference": 20 if evidence.metric_vertical_reference else 0,
        "reference_independence": 15
        if evidence.reference_independence is IndependenceLevel.CONFIRMED
        else 8 if evidence.reference_independence is IndependenceLevel.PROBABLY else 0,
        "timebase_compatibility": 15 if evidence.timebase_compatible else 0,
        "independent_runs": min(10, max(0, evidence.independent_runs) * 3),
        "nonoverlap_intervals": min(10, max(0, evidence.nonoverlap_nonzero_intervals) // 2),
        "event_rate_diversity": 5 if evidence.event_rate_analyzable else 0,
        "device_domain_diversity": 5 if evidence.independent_scenes >= 2 else 0,
        "license_reproducibility": 5 if evidence.license_allows_research else 0,
    }
    return CandidateScore(evidence.dataset_id, sum(components.values()), components, decision.value)
