"""Causal event and multi-horizon uncertainty heads for Phase 7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from barofusion.models.event_residual_model import EventResidualMeanModel


@dataclass(frozen=True)
class ProbabilisticResidualOutput:
    residual_mean: torch.Tensor
    event_variance_m2: torch.Tensor
    unconstrained_log_variance: torch.Tensor
    event_representation: torch.Tensor
    event_mask: torch.Tensor


class PositiveVarianceTransform(nn.Module):
    """Map an unconstrained value to finite positive variance in m²."""

    def __init__(
        self,
        *,
        sigma_min_m: float = 0.01,
        log_variance_min: float = -12.0,
        log_variance_max: float = 8.0,
    ) -> None:
        super().__init__()
        if sigma_min_m <= 0:
            raise ValueError("sigma_min_m must be positive")
        if log_variance_min >= log_variance_max:
            raise ValueError("invalid log-variance clipping bounds")
        self.sigma_min_m = float(sigma_min_m)
        self.log_variance_min = float(log_variance_min)
        self.log_variance_max = float(log_variance_max)

    def forward(self, unconstrained: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(unconstrained).all():
            raise FloatingPointError("unconstrained variance contains NaN or Inf")
        clipped = unconstrained.clamp(
            self.log_variance_min, self.log_variance_max
        )
        variance = F.softplus(clipped) + self.sigma_min_m**2
        if not torch.isfinite(variance).all() or bool((variance <= 0).any()):
            raise FloatingPointError("variance transform produced invalid values")
        return variance


class FixedVarianceHead(nn.Module):
    """One trainable global variance shared by all valid events."""

    def __init__(self, initial_unconstrained: float = -4.0) -> None:
        super().__init__()
        self.unconstrained = nn.Parameter(torch.tensor(float(initial_unconstrained)))

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        return self.unconstrained.expand(representation.shape[:-1])


class HeteroscedasticVarianceHead(nn.Module):
    """Input-dependent event variance head."""

    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        return self.network(representation).squeeze(-1)


class DirectHorizonVarianceHead(nn.Module):
    """Predict interval variance from only representations inside the interval.

    The end representation is causal by construction. Mean/max pooling is over
    ``[start, end)`` only; no representation after the horizon end is read.
    """

    def __init__(self, representation_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * representation_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _context(
        representation: torch.Tensor,
        *,
        start: int,
        end: int,
        group: float,
        family_index: int,
    ) -> torch.Tensor:
        interval = representation[start:end]
        scalar_context = representation.new_tensor(
            [float(torch.log1p(representation.new_tensor(float(group)))), float(family_index)]
        )
        return torch.cat([interval.mean(dim=0), interval[-1], scalar_context])

    def one(
        self,
        representation: torch.Tensor,
        *,
        start: int,
        end: int,
        group: float,
        family_index: int,
    ) -> torch.Tensor:
        if representation.ndim != 2:
            raise ValueError("one sequence representation must be [E,D]")
        if start < 0 or end <= start or end > representation.shape[0]:
            raise ValueError("horizon index outside event representation")
        context = self._context(
            representation,
            start=start,
            end=end,
            group=group,
            family_index=family_index,
        )
        return self.network(context).squeeze(-1)

    def forward(
        self,
        representation: torch.Tensor,
        horizon_records: list[list[dict[str, Any]]],
        *,
        family_index: int,
    ) -> list[torch.Tensor]:
        results: list[torch.Tensor] = []
        for batch_index, records in enumerate(horizon_records):
            if not records:
                results.append(representation[batch_index].new_empty((0,)))
                continue
            contexts = torch.stack(
                [
                    self._context(
                        representation[batch_index],
                        start=int(record["start_position"]),
                        end=int(record["end_position"]),
                        group=float(record["group"]),
                        family_index=family_index,
                    )
                    for record in records
                ]
            )
            results.append(self.network(contexts).squeeze(-1))
        return results


class EventResidualUncertaintyModel(nn.Module):
    """Phase 6 mean backbone plus fixed or heteroscedastic variance heads."""

    def __init__(
        self,
        mean_model: EventResidualMeanModel,
        *,
        variance_type: str,
        variance_hidden: int = 32,
        horizon_hidden: int = 32,
        sigma_min_m: float = 0.01,
        log_variance_min: float = -12.0,
        log_variance_max: float = 8.0,
    ) -> None:
        super().__init__()
        if variance_type not in {"fixed", "heteroscedastic"}:
            raise ValueError(f"unknown variance type: {variance_type}")
        self.mean_model = mean_model
        self.variance_type = variance_type
        self.variance_head: nn.Module
        if variance_type == "fixed":
            self.variance_head = FixedVarianceHead()
        else:
            self.variance_head = HeteroscedasticVarianceHead(
                mean_model.representation_dim, variance_hidden
            )
        self.direct_horizon_head = DirectHorizonVarianceHead(
            mean_model.representation_dim, horizon_hidden
        )
        self.variance_transform = PositiveVarianceTransform(
            sigma_min_m=sigma_min_m,
            log_variance_min=log_variance_min,
            log_variance_max=log_variance_max,
        )

    def set_mean_trainable(self, trainable: bool) -> None:
        for parameter in self.mean_model.parameters():
            parameter.requires_grad = bool(trainable)

    def forward(
        self,
        *,
        imu_values: torch.Tensor,
        imu_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> ProbabilisticResidualOutput:
        representation = self.mean_model.encode_events(
            imu_values=imu_values,
            imu_mask=imu_mask,
            event_features=event_features,
            event_mask=event_mask,
        )
        residual_mean = self.mean_model.residual_head(representation).squeeze(-1)
        raw = self.variance_head(representation)
        variance = self.variance_transform(raw)
        residual_mean = residual_mean.masked_fill(~event_mask, 0.0)
        variance = variance.masked_fill(~event_mask, 0.0)
        raw = raw.masked_fill(~event_mask, 0.0)
        return ProbabilisticResidualOutput(
            residual_mean,
            variance,
            raw,
            representation,
            event_mask,
        )

    def direct_horizon_variances(
        self,
        representation: torch.Tensor,
        horizon_records: list[list[dict[str, Any]]],
        *,
        family_index: int,
    ) -> list[torch.Tensor]:
        raw = self.direct_horizon_head(
            representation, horizon_records, family_index=family_index
        )
        return [self.variance_transform(item) for item in raw]

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
