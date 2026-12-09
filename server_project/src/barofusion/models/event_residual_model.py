"""Causal ADVIO event residual mean model used in Phase 6."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from barofusion.models.imu_interval_encoder import IMUIntervalEncoder


@dataclass(frozen=True)
class ResidualModelOutput:
    residual_mean: torch.Tensor
    event_mask: torch.Tensor


class EventResidualMeanModel(nn.Module):
    """Predict one fixed-physics residual mean per native pressure event.

    Variance is intentionally absent. Sequence/device identifiers are not model
    inputs. A GRU call always starts from zeros unless an explicit state is
    supplied, and training/evaluation never carries state across sequences.
    """

    def __init__(
        self,
        *,
        event_feature_dim: int,
        variant: str = "full",
        imu_channels: tuple[int, ...] = (32, 48, 64),
        imu_kernel_size: int = 3,
        imu_dropout: float = 0.05,
        barometer_hidden: int = 48,
        event_gru_hidden: int = 64,
        head_hidden: int = 32,
    ) -> None:
        super().__init__()
        allowed = {
            "full",
            "barometer_mlp",
            "independent_event",
            "barometer_gru",
            "imu_only",
        }
        if variant not in allowed:
            raise ValueError(f"unknown residual model variant: {variant}")
        self.variant = variant
        self.uses_imu = variant in {"full", "independent_event", "imu_only"}
        self.uses_barometer = variant != "imu_only"
        self.uses_event_gru = variant in {"full", "barometer_gru", "imu_only"}
        self.imu_encoder = (
            IMUIntervalEncoder(
                channels=imu_channels,
                kernel_size=imu_kernel_size,
                dropout=imu_dropout,
            )
            if self.uses_imu
            else None
        )
        self.event_encoder = (
            nn.Sequential(
                nn.Linear(event_feature_dim, barometer_hidden),
                nn.LayerNorm(barometer_hidden),
                nn.SiLU(),
                nn.Linear(barometer_hidden, barometer_hidden),
                nn.SiLU(),
            )
            if self.uses_barometer
            else None
        )
        fused_dim = (barometer_hidden if self.event_encoder is not None else 0) + (
            self.imu_encoder.output_dim if self.imu_encoder is not None else 0
        )
        self.event_gru = (
            nn.GRU(fused_dim, event_gru_hidden, batch_first=True)
            if self.uses_event_gru
            else None
        )
        head_input = event_gru_hidden if self.event_gru is not None else fused_dim
        self.representation_dim = head_input
        self.residual_head = nn.Sequential(
            nn.Linear(head_input, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 1),
        )

    def encode_events(
        self,
        *,
        imu_values: torch.Tensor,
        imu_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the causal event representation used by the mean head."""

        if event_features.ndim != 3:
            raise ValueError("event_features must have shape [B,E,F]")
        if event_mask.shape != event_features.shape[:2]:
            raise ValueError("event_mask must match batch/event dimensions")
        encoded = []
        if self.event_encoder is not None:
            encoded.append(self.event_encoder(event_features))
        if self.imu_encoder is not None:
            encoded.insert(0, self.imu_encoder(imu_values, imu_mask))
        fused = torch.cat(encoded, dim=-1)
        fused = fused * event_mask.unsqueeze(-1).to(fused.dtype)
        if self.event_gru is not None:
            if initial_state is None:
                initial_state = torch.zeros(
                    1,
                    fused.shape[0],
                    self.event_gru.hidden_size,
                    device=fused.device,
                    dtype=fused.dtype,
                )
            temporal, _ = self.event_gru(fused, initial_state)
        else:
            temporal = fused
        return temporal * event_mask.unsqueeze(-1).to(temporal.dtype)

    def forward(
        self,
        *,
        imu_values: torch.Tensor,
        imu_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> ResidualModelOutput:
        temporal = self.encode_events(
            imu_values=imu_values,
            imu_mask=imu_mask,
            event_features=event_features,
            event_mask=event_mask,
            initial_state=initial_state,
        )
        prediction = self.residual_head(temporal).squeeze(-1)
        prediction = prediction.masked_fill(~event_mask, 0.0)
        return ResidualModelOutput(prediction, event_mask)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def combine_physics_and_residual(
    physical_delta_height: torch.Tensor,
    predicted_residual: torch.Tensor,
) -> torch.Tensor:
    if physical_delta_height.shape != predicted_residual.shape:
        raise ValueError("physics and residual tensors must have equal shape")
    return physical_delta_height + predicted_residual
