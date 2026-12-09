"""Hard eligibility gates for third-dataset candidates.

This module deliberately contains no model, checkpoint, or inference code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterable


class EligibilityDecision(StrEnum):
    FULL = "Full Eligible"
    LIMITED = "Limited Eligible"
    MECHANISM_ONLY = "Mechanism-Only Eligible"
    NOT_ELIGIBLE = "Not Eligible"
    METADATA_INSUFFICIENT = "Metadata Insufficient"


class IndependenceLevel(StrEnum):
    CONFIRMED = "confirmed_independent"
    PROBABLY = "probably_independent"
    UNKNOWN = "unknown"
    NOT_INDEPENDENT = "not_independent"


@dataclass(frozen=True)
class CandidateEvidence:
    dataset_id: str
    raw_pressure: bool | None
    raw_pressure_timestamp: bool | None
    pressure_unit_known: bool | None
    native_event_stream: bool | None
    metric_vertical_reference: bool | None
    reference_independence: IndependenceLevel
    timebase_compatible: bool | None
    independent_runs: int
    nonoverlap_nonzero_intervals: int
    independent_scenes: int
    event_rate_analyzable: bool | None
    license_allows_research: bool | None
    cross_floor_motion: bool | None = None


@dataclass(frozen=True)
class EligibilityResult:
    dataset_id: str
    decision: EligibilityDecision
    reasons: tuple[str, ...]
    evidence: CandidateEvidence

    def as_row(self) -> dict[str, object]:
        row = asdict(self.evidence)
        row["reference_independence"] = self.evidence.reference_independence.value
        row.update(decision=self.decision.value, reasons=";".join(self.reasons))
        return row


def evaluate_eligibility(evidence: CandidateEvidence) -> EligibilityResult:
    """Apply Phase 11.6 gates without inferring missing evidence."""

    reasons: list[str] = []
    explicit_failures = {
        "raw_pressure": evidence.raw_pressure,
        "raw_pressure_timestamp": evidence.raw_pressure_timestamp,
        "pressure_unit_known": evidence.pressure_unit_known,
        "native_event_stream": evidence.native_event_stream,
        "metric_vertical_reference": evidence.metric_vertical_reference,
        "timebase_compatible": evidence.timebase_compatible,
        "license_allows_research": evidence.license_allows_research,
    }
    for name, value in explicit_failures.items():
        if value is False:
            reasons.append(f"failed_{name}")
    if evidence.reference_independence is IndependenceLevel.NOT_INDEPENDENT:
        reasons.append("reference_uses_pressure")
    if explicit_failures["metric_vertical_reference"] is False:
        reasons.append("no_trustworthy_metric_z")
    if reasons:
        return EligibilityResult(
            evidence.dataset_id,
            EligibilityDecision.NOT_ELIGIBLE,
            tuple(dict.fromkeys(reasons)),
            evidence,
        )

    unknown_fields = [name for name, value in explicit_failures.items() if value is None]
    if evidence.reference_independence is IndependenceLevel.UNKNOWN:
        unknown_fields.append("reference_independence")
    if unknown_fields:
        return EligibilityResult(
            evidence.dataset_id,
            EligibilityDecision.METADATA_INSUFFICIENT,
            tuple(f"unknown_{name}" for name in unknown_fields),
            evidence,
        )

    core_confirmed = (
        evidence.raw_pressure is True
        and evidence.raw_pressure_timestamp is True
        and evidence.pressure_unit_known is True
        and evidence.native_event_stream is True
        and evidence.metric_vertical_reference is True
        and evidence.timebase_compatible is True
        and evidence.license_allows_research is True
    )
    if not core_confirmed:
        return EligibilityResult(
            evidence.dataset_id,
            EligibilityDecision.NOT_ELIGIBLE,
            ("core_gate_not_satisfied",),
            evidence,
        )

    if (
        evidence.reference_independence is IndependenceLevel.CONFIRMED
        and evidence.independent_runs >= 3
        and evidence.nonoverlap_nonzero_intervals >= 20
        and evidence.independent_scenes >= 2
        and evidence.event_rate_analyzable is True
    ):
        return EligibilityResult(
            evidence.dataset_id, EligibilityDecision.FULL, (), evidence
        )

    if (
        evidence.reference_independence
        in {IndependenceLevel.CONFIRMED, IndependenceLevel.PROBABLY}
        and evidence.independent_runs >= 2
        and evidence.nonoverlap_nonzero_intervals >= 10
    ):
        limited_reasons = []
        if evidence.reference_independence is IndependenceLevel.PROBABLY:
            limited_reasons.append("reference_only_probably_independent")
        if evidence.independent_runs < 3:
            limited_reasons.append("fewer_than_three_independent_runs")
        if evidence.nonoverlap_nonzero_intervals < 20:
            limited_reasons.append("fewer_than_twenty_nonoverlap_intervals")
        if evidence.independent_scenes < 2:
            limited_reasons.append("fewer_than_two_scenes")
        if evidence.event_rate_analyzable is not True:
            limited_reasons.append("event_rate_variation_not_established")
        return EligibilityResult(
            evidence.dataset_id,
            EligibilityDecision.LIMITED,
            tuple(limited_reasons),
            evidence,
        )

    if (
        evidence.reference_independence is IndependenceLevel.CONFIRMED
        and evidence.independent_runs >= 1
        and evidence.nonoverlap_nonzero_intervals >= 1
    ):
        return EligibilityResult(
            evidence.dataset_id,
            EligibilityDecision.MECHANISM_ONLY,
            ("insufficient_independent_runs_or_intervals",),
            evidence,
        )

    return EligibilityResult(
        evidence.dataset_id,
        EligibilityDecision.NOT_ELIGIBLE,
        ("no_eligible_metric_intervals",),
        evidence,
    )


FORBIDDEN_AUDIT_TOKENS = (
    "torch.load(",
    "load_state_dict(",
    "best.pt",
    "sampling_rate_sweep",
    "evaluate_perfloc_zero_shot",
)


def assert_audit_only_sources(paths: Iterable[str | Path]) -> None:
    """Reject Phase 11.6 sources that attempt model/checkpoint execution."""

    for path in map(Path, paths):
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_AUDIT_TOKENS:
            if token in text:
                raise ValueError(f"Forbidden Phase 11.6 token {token!r} in {path}")
