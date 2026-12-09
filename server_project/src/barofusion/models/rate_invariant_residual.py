"""Sampling-rate-aware residual heads for Phase 8.5.

The heads predict an event correction, but parameterize it as a rate or as a
bounded perturbation of the physical increment.  This prevents a harmless
increase in pressure event rate from multiplying an unconstrained offset.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from barofusion.models.event_residual_model import EventResidualMeanModel


PARAMETERIZATIONS = (
    "direct",
    "residual_rate",
    "bounded_residual_rate",
    "dynamic_scale",
    "bounded_scale_drift",
)


@dataclass(frozen=True)
class RateInvariantOutput:
    residual_mean: torch.Tensor
    event_mask: torch.Tensor
    raw_controls: torch.Tensor
    dynamic_scale: torch.Tensor | None = None
    drift_rate_mps: torch.Tensor | None = None


class RateInvariantResidualModel(nn.Module):
    """Apply a physically interpretable transformation to a causal backbone."""

    def __init__(
        self,
        *,
        event_feature_dim: int,
        parameterization: str,
        delta_t_mean_s: float,
        delta_t_std_s: float,
        alpha: float,
        b_max_mps: float,
        variant: str = "barometer_mlp",
        imu_channels: tuple[int, ...] = (24, 32, 48),
        imu_kernel_size: int = 3,
        imu_dropout: float = 0.05,
        barometer_hidden: int = 40,
        event_gru_hidden: int = 64,
        head_hidden: int = 32,
    ) -> None:
        super().__init__()
        if parameterization not in PARAMETERIZATIONS:
            raise ValueError(f"unknown parameterization: {parameterization}")
        if delta_t_std_s <= 0 or alpha <= 0 or b_max_mps <= 0:
            raise ValueError("delta_t std, alpha and b_max must be positive")
        self.parameterization = parameterization
        self.delta_t_mean_s = float(delta_t_mean_s)
        self.delta_t_std_s = float(delta_t_std_s)
        self.alpha = float(alpha)
        self.b_max_mps = float(b_max_mps)
        self.backbone = EventResidualMeanModel(
            event_feature_dim=event_feature_dim,
            variant=variant,
            imu_channels=imu_channels,
            imu_kernel_size=imu_kernel_size,
            imu_dropout=imu_dropout,
            barometer_hidden=barometer_hidden,
            event_gru_hidden=event_gru_hidden,
            head_hidden=head_hidden,
        )
        # The original head is intentionally not part of the new model.  Only
        # the causal representation is reused.
        self.backbone.residual_head = nn.Identity()
        controls = 2 if parameterization == "bounded_scale_drift" else 1
        self.parameter_head = nn.Sequential(
            nn.Linear(self.backbone.representation_dim, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, controls),
        )

    def forward(
        self,
        *,
        imu_values: torch.Tensor,
        imu_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> RateInvariantOutput:
        representation = self.backbone.encode_events(
            imu_values=imu_values,
            imu_mask=imu_mask,
            event_features=event_features,
            event_mask=event_mask,
            initial_state=initial_state,
        )
        controls = self.parameter_head(representation)
        physical = event_features[..., 3]
        delta_t = (
            event_features[..., 4] * self.delta_t_std_s + self.delta_t_mean_s
        ).clamp_min(0.0)
        dynamic_scale = None
        drift_rate = None
        raw = controls[..., 0]
        if self.parameterization == "direct":
            correction = raw
        elif self.parameterization == "residual_rate":
            drift_rate = raw
            correction = drift_rate * delta_t
        elif self.parameterization == "bounded_residual_rate":
            drift_rate = self.b_max_mps * torch.tanh(raw)
            correction = drift_rate * delta_t
        elif self.parameterization == "dynamic_scale":
            dynamic_scale = 1.0 + self.alpha * torch.tanh(raw)
            correction = (dynamic_scale - 1.0) * physical
        else:
            dynamic_scale = 1.0 + self.alpha * torch.tanh(raw)
            drift_rate = self.b_max_mps * torch.tanh(controls[..., 1])
            correction = (dynamic_scale - 1.0) * physical + drift_rate * delta_t
        correction = correction.masked_fill(~event_mask, 0.0)
        if dynamic_scale is not None:
            dynamic_scale = dynamic_scale.masked_fill(~event_mask, 1.0)
        if drift_rate is not None:
            drift_rate = drift_rate.masked_fill(~event_mask, 0.0)
        return RateInvariantOutput(
            correction,
            event_mask,
            controls,
            dynamic_scale,
            drift_rate,
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
