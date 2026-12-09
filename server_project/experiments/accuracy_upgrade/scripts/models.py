"""Causal fixed-window candidates for the accuracy-upgrade experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass
class WindowOutput:
    prediction: torch.Tensor
    residual: torch.Tensor
    variance: torch.Tensor
    parameters: dict[str, torch.Tensor]


class LocallyIdentityHead(nn.Module):
    def __init__(self, input_dim: int, bound_m: float, *, linear: bool) -> None:
        super().__init__()
        if bound_m <= 0:
            raise ValueError("positive source-training bound required")
        self.linear = nn.Linear(input_dim, 1)
        self.bound_m = float(bound_m)
        self.unbounded = bool(linear)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.linear(features).squeeze(-1)
        if self.unbounded:
            return raw
        # Unit derivative at the origin; unlike B*tanh(raw), the local scale
        # does not collapse when B is small.
        return self.bound_m * torch.tanh(raw / self.bound_m)


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        current = input_dim
        for _ in range(layers):
            modules.extend(
                [nn.Linear(current, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            )
            current = hidden
        self.network = nn.Sequential(*modules)
        self.output_dim = current

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.left_padding = 2 * int(dilation)
        self.convolution = nn.Conv1d(
            channels, channels, kernel_size=3, dilation=dilation
        )
        self.normalization = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        padded = nn.functional.pad(values, (self.left_padding, 0))
        update = self.convolution(padded)
        update = self.dropout(nn.functional.silu(self.normalization(update)))
        return values + update


class TCNEncoder(nn.Module):
    def __init__(
        self,
        event_dim: int,
        hidden: int,
        dilations: list[int] | tuple[int, ...],
    ) -> None:
        super().__init__()
        self.input = nn.Conv1d(event_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [CausalConvBlock(hidden, int(dilation)) for dilation in dilations]
        )
        self.output_dim = 2 * hidden

    def forward(self, events: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        values = self.input(events.transpose(1, 2))
        values = values * mask[:, None, :]
        for block in self.blocks:
            values = block(values)
            values = values * mask[:, None, :]
        count = mask.sum(1).clamp_min(1).to(values.dtype)
        mean = values.sum(2) / count[:, None]
        last_index = (mask.sum(1) - 1).clamp_min(0)
        last = values.transpose(1, 2)[
            torch.arange(len(values), device=values.device), last_index
        ]
        return torch.cat([mean, last], dim=1)


class GRUEncoder(nn.Module):
    def __init__(self, event_dim: int, hidden: int, layers: int = 1) -> None:
        super().__init__()
        self.gru = nn.GRU(event_dim, hidden, num_layers=layers, batch_first=True)
        self.output_dim = hidden

    def forward(self, events: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        length = mask.sum(1).to(torch.int64).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            events, length, batch_first=True, enforce_sorted=False
        )
        _, state = self.gru(packed)
        return state[-1]


class FreeResidualModel(nn.Module):
    def __init__(
        self,
        *,
        scalar_dim: int,
        event_dim: int,
        family: str,
        hidden: int,
        layers: int,
        dilations: list[int] | tuple[int, ...],
        bound_m: float,
        linear_head: bool,
        end_to_end: bool,
    ) -> None:
        super().__init__()
        self.family = family
        self.end_to_end = bool(end_to_end)
        if family == "wr_mlp":
            self.sequence = None
            self.encoder = MLPEncoder(scalar_dim, hidden, layers)
        elif family in {"wr_tcn", "w_e2e"}:
            self.sequence = TCNEncoder(event_dim, hidden, dilations)
            self.encoder = MLPEncoder(
                scalar_dim + self.sequence.output_dim, hidden, 2
            )
        elif family == "wr_gru":
            self.sequence = GRUEncoder(event_dim, hidden, layers=1)
            self.encoder = MLPEncoder(
                scalar_dim + self.sequence.output_dim, hidden, 2
            )
        else:
            raise ValueError(f"unsupported free-residual family: {family}")
        self.mean_head = LocallyIdentityHead(
            self.encoder.output_dim, bound_m, linear=linear_head or end_to_end
        )
        self.variance_head = nn.Linear(self.encoder.output_dim, 1)

    def forward(
        self,
        scalar: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        physics: torch.Tensor,
        duration: torch.Tensor,
    ) -> WindowOutput:
        if self.sequence is None:
            combined = scalar
        else:
            combined = torch.cat([scalar, self.sequence(events, event_mask)], dim=1)
        encoded = self.encoder(combined)
        learned = self.mean_head(encoded)
        prediction = learned if self.end_to_end else physics + learned
        residual = prediction - physics
        variance = nn.functional.softplus(self.variance_head(encoded).squeeze(-1)) + 1e-6
        return WindowOutput(prediction, residual, variance, {})


class PhysicsParameterModel(nn.Module):
    def __init__(
        self,
        *,
        scalar_dim: int,
        hidden: int,
        layers: int,
        family: str,
        scale_limit: float,
        drift_limit_mps: float,
        teff_log_limit: float,
        temperature_k: float,
    ) -> None:
        super().__init__()
        if family not in {"ppn_affine", "ppn_teff"}:
            raise ValueError(f"invalid PPN family: {family}")
        self.family = family
        self.encoder = MLPEncoder(scalar_dim, hidden, layers)
        self.parameter_head = nn.Linear(self.encoder.output_dim, 2)
        self.variance_head = nn.Linear(self.encoder.output_dim, 1)
        self.scale_limit = float(scale_limit)
        self.drift_limit_mps = float(drift_limit_mps)
        self.teff_log_limit = float(teff_log_limit)
        self.temperature_k = float(temperature_k)

    def forward(
        self,
        scalar: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        physics: torch.Tensor,
        duration: torch.Tensor,
    ) -> WindowOutput:
        encoded = self.encoder(scalar)
        raw = self.parameter_head(encoded)
        drift = self.drift_limit_mps * torch.tanh(raw[:, 1])
        parameters: dict[str, torch.Tensor] = {"drift_rate_mps": drift}
        if self.family == "ppn_affine":
            scale_delta = self.scale_limit * torch.tanh(raw[:, 0])
            prediction = (1.0 + scale_delta) * physics + drift * duration
            parameters["scale_delta"] = scale_delta
        else:
            temperature = self.temperature_k * torch.exp(
                self.teff_log_limit * torch.tanh(raw[:, 0])
            )
            prediction = physics * (temperature / self.temperature_k) + drift * duration
            parameters["effective_temperature_k"] = temperature
        residual = prediction - physics
        variance = nn.functional.softplus(self.variance_head(encoded).squeeze(-1)) + 1e-6
        return WindowOutput(prediction, residual, variance, parameters)


def build_model(
    spec: dict[str, Any],
    *,
    scalar_dim: int,
    event_dim: int,
    bound_m: float,
    ppn_config: dict[str, Any],
    force_linear_head: bool = False,
) -> nn.Module:
    family = str(spec["family"])
    if family.startswith("ppn_"):
        return PhysicsParameterModel(
            scalar_dim=scalar_dim,
            hidden=int(spec["hidden"]),
            layers=int(spec["layers"]),
            family=family,
            scale_limit=float(ppn_config["scale_limit"]),
            drift_limit_mps=float(ppn_config["drift_rate_limit_mps"]),
            teff_log_limit=float(ppn_config["teff_log_limit"]),
            temperature_k=float(ppn_config["reference_temperature_k"]),
        )
    return FreeResidualModel(
        scalar_dim=scalar_dim,
        event_dim=event_dim,
        family=family,
        hidden=int(spec["hidden"]),
        layers=int(spec.get("layers", 2)),
        dilations=spec.get("dilations", [1, 2, 4, 8]),
        bound_m=bound_m,
        linear_head=force_linear_head or str(spec.get("head", "linear")) == "linear",
        end_to_end=family == "w_e2e",
    )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

