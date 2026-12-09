"""Matched-architecture residual models for the Phase 12C factorial study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from barofusion.models.event_residual_model import EventResidualMeanModel


FACTORIAL_SPECS: dict[str, dict[str, bool]] = {
    "direct_unbounded": {"time_scaled": False, "bounded": False},
    "direct_bounded": {"time_scaled": False, "bounded": True},
    "rate_unbounded": {"time_scaled": True, "bounded": False},
    "rate_bounded": {"time_scaled": True, "bounded": True},
}


@dataclass(frozen=True)
class FactorialResidualOutput:
    residual_mean: torch.Tensor
    event_mask: torch.Tensor
    raw_output: torch.Tensor
    normalized_output: torch.Tensor
    saturation_mask_90: torch.Tensor


class FactorialResidualModel(nn.Module):
    """Change physical-time scaling and the scaled-tanh output head.

    Every condition contains the same causal barometer MLP and scalar head.
    The two factorial switches are parameter-free output transforms.  The
    bounded branch is ``B * tanh(raw)``: it combines source-quantile scaling,
    response rescaling, gradient scaling, and smooth saturation, and is not a
    saturation-only or pure-bounding intervention.
    """

    def __init__(
        self,
        *,
        condition: str,
        event_feature_dim: int,
        delta_t_mean_s: float,
        delta_t_std_s: float,
        output_bound: float | None,
        imu_channels: tuple[int, ...] = (24, 32, 48),
        imu_kernel_size: int = 3,
        imu_dropout: float = 0.05,
        barometer_hidden: int = 40,
        event_gru_hidden: int = 64,
        head_hidden: int = 32,
    ) -> None:
        super().__init__()
        if condition not in FACTORIAL_SPECS:
            raise ValueError(f"unknown factorial condition: {condition}")
        if delta_t_std_s <= 0:
            raise ValueError("delta_t_std_s must be positive")
        bounded = FACTORIAL_SPECS[condition]["bounded"]
        if bounded and (output_bound is None or float(output_bound) <= 0):
            raise ValueError("bounded conditions require a positive checkpoint bound")
        if not bounded and output_bound is not None:
            raise ValueError("unbounded conditions cannot receive an output bound")
        self.condition = condition
        self.time_scaled = FACTORIAL_SPECS[condition]["time_scaled"]
        self.bounded = bounded
        self.delta_t_mean_s = float(delta_t_mean_s)
        self.delta_t_std_s = float(delta_t_std_s)
        self.output_bound = None if output_bound is None else float(output_bound)
        self.backbone = EventResidualMeanModel(
            event_feature_dim=event_feature_dim,
            variant="barometer_mlp",
            imu_channels=imu_channels,
            imu_kernel_size=imu_kernel_size,
            imu_dropout=imu_dropout,
            barometer_hidden=barometer_hidden,
            event_gru_hidden=event_gru_hidden,
            head_hidden=head_hidden,
        )

    def forward(
        self,
        *,
        imu_values: torch.Tensor,
        imu_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> FactorialResidualOutput:
        representation = self.backbone.encode_events(
            imu_values=imu_values,
            imu_mask=imu_mask,
            event_features=event_features,
            event_mask=event_mask,
            initial_state=initial_state,
        )
        raw = self.backbone.residual_head(representation).squeeze(-1)
        normalized = torch.tanh(raw) if self.bounded else raw
        correction = normalized
        if self.bounded:
            correction = correction * float(self.output_bound)
        if self.time_scaled:
            delta_t = (
                event_features[..., 4] * self.delta_t_std_s
                + self.delta_t_mean_s
            ).clamp_min(0.0)
            correction = correction * delta_t
        correction = correction.masked_fill(~event_mask, 0.0)
        raw = raw.masked_fill(~event_mask, 0.0)
        normalized = normalized.masked_fill(~event_mask, 0.0)
        saturation = (normalized.abs() > 0.90) & event_mask if self.bounded else torch.zeros_like(event_mask)
        return FactorialResidualOutput(
            residual_mean=correction,
            event_mask=event_mask,
            raw_output=raw,
            normalized_output=normalized,
            saturation_mask_90=saturation,
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def architecture_signature(self) -> dict[str, Any]:
        return {
            "module": "FactorialResidualModel",
            "backbone": "barometer_mlp",
            "parameter_count": self.parameter_count,
            "state_shapes": {
                name: list(parameter.shape)
                for name, parameter in self.state_dict().items()
            },
        }


def phase12c_model_from_checkpoint(
    checkpoint: dict[str, Any],
    *,
    normalizer: Any,
    model_settings: dict[str, Any],
) -> FactorialResidualModel:
    """Construct only from explicit checkpoint metadata; no bound default exists."""

    provenance = checkpoint.get("provenance", {})
    condition = provenance.get("condition")
    if condition not in FACTORIAL_SPECS:
        raise ValueError("checkpoint is missing a valid Phase 12C condition")
    bound = provenance.get("output_bound")
    if FACTORIAL_SPECS[str(condition)]["bounded"] and bound is None:
        raise ValueError("bounded checkpoint is missing output_bound metadata")
    if not FACTORIAL_SPECS[str(condition)]["bounded"]:
        bound = None
    delta_t = normalizer.statistics["delta_t_s"]
    model = FactorialResidualModel(
        condition=str(condition),
        event_feature_dim=int(model_settings["event_feature_dim"]),
        delta_t_mean_s=float(delta_t.mean),
        delta_t_std_s=float(delta_t.std),
        output_bound=None if bound is None else float(bound),
        imu_channels=tuple(model_settings["imu_channels"]),
        imu_kernel_size=int(model_settings["imu_kernel_size"]),
        imu_dropout=float(model_settings["imu_dropout"]),
        barometer_hidden=int(model_settings["barometer_hidden"]),
        event_gru_hidden=int(model_settings["event_gru_hidden"]),
        head_hidden=int(model_settings["head_hidden"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    return model
