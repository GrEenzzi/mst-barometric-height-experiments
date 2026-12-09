"""Conservative provenance classification for vertical references."""

from __future__ import annotations

from dataclasses import dataclass

from .eligibility import IndependenceLevel


@dataclass(frozen=True)
class ReferenceProvenance:
    system_name: str
    hardware: str
    algorithm: str
    official_description: str
    pressure_used: bool | None
    surveyed_vertical: bool | None
    independence: IndependenceLevel
    evidence_source: str
    confidence: str


def assess_reference_independence(
    description: str,
    *,
    evidence_source: str,
) -> ReferenceProvenance:
    text = description.lower()
    pressure_terms = ("barometric altitude", "barometer-derived", "pressure-derived")
    confirmed_terms = (
        "total station",
        "motion capture",
        "laser survey",
        "surveyed elevation",
        "rtk reference",
        "reference gnss",
    )
    probable_terms = (
        "ground truth trajectory",
        "reference trajectory",
        "reference solution",
        "surveyed point",
    )
    if any(term in text for term in pressure_terms):
        level = IndependenceLevel.NOT_INDEPENDENT
        pressure_used: bool | None = True
        surveyed: bool | None = False
        confidence = "high"
    elif any(term in text for term in confirmed_terms) and (
        "barometer" not in text
        or "without barometer" in text
        or "barometer not used" in text
        or "no barometer" in text
    ):
        level = IndependenceLevel.CONFIRMED
        pressure_used = False
        surveyed = True
        confidence = "high"
    elif any(term in text for term in probable_terms):
        level = IndependenceLevel.PROBABLY
        pressure_used = None
        surveyed = None
        confidence = "medium"
    else:
        level = IndependenceLevel.UNKNOWN
        pressure_used = None
        surveyed = None
        confidence = "low"
    return ReferenceProvenance(
        system_name="official reference",
        hardware="not established",
        algorithm="not established",
        official_description=description,
        pressure_used=pressure_used,
        surveyed_vertical=surveyed,
        independence=level,
        evidence_source=evidence_source,
        confidence=confidence,
    )
