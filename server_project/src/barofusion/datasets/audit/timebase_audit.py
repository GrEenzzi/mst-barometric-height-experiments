"""Allow only documented pressure/reference clock mappings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimebaseDecision:
    compatible: bool | None
    mapping_rule: str
    evidence: str
    uncertainty_s: float | None
    rejection_reason: str


ALLOWED_MAPPING_RULES = {
    "same_log_common_timestamp",
    "official_parser_mapping",
    "official_documented_offset",
    "official_sync_event",
}

FORBIDDEN_MAPPING_RULES = {
    "pressure_z_cross_correlation",
    "minimize_height_error",
    "manual_visual_shift",
    "model_output_alignment",
}


def assess_timebase(mapping_rule: str | None, evidence: str = "") -> TimebaseDecision:
    if mapping_rule in FORBIDDEN_MAPPING_RULES:
        raise ValueError(f"Forbidden target-informed time alignment: {mapping_rule}")
    if mapping_rule in ALLOWED_MAPPING_RULES:
        return TimebaseDecision(True, str(mapping_rule), evidence, None, "")
    if mapping_rule is None or mapping_rule == "unknown":
        return TimebaseDecision(None, "unknown", evidence, None, "official_sync_not_established")
    return TimebaseDecision(False, str(mapping_rule), evidence, None, "unsupported_clock_mapping")
