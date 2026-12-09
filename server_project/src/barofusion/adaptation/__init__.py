"""Safe sparse-label adaptation utilities."""

from .physical_calibration import (
    CalibrationResult,
    fit_drift_only,
    fit_scale_drift,
    fit_scale_only,
)
from .residual_rate_adapter import fit_rate_affine, fit_rate_bias
from .safety_gate import SafetyResult, apply_safe_correction, shrinkage_gate

__all__ = [
    "CalibrationResult",
    "SafetyResult",
    "apply_safe_correction",
    "fit_drift_only",
    "fit_rate_affine",
    "fit_rate_bias",
    "fit_scale_drift",
    "fit_scale_only",
    "shrinkage_gate",
]
