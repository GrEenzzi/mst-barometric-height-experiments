"""Leakage-safe Gaussian objectives for event and cumulative height residuals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ProbabilisticLossWeights:
    event: float = 1.0
    event_horizon: float = 0.5
    time_horizon: float = 0.5
    direct_horizon: float = 0.25


@dataclass(frozen=True)
class ProbabilisticLossResult:
    total: torch.Tensor
    event: torch.Tensor
    event_horizon: torch.Tensor
    time_horizon: torch.Tensor
    direct_horizon: torch.Tensor


def gaussian_nll(
    prediction: torch.Tensor,
    target: torch.Tensor,
    variance_m2: torch.Tensor,
) -> torch.Tensor:
    """Element-wise Gaussian NLL without the irrelevant log(2*pi) constant."""

    if prediction.shape != target.shape or prediction.shape != variance_m2.shape:
        raise ValueError("prediction, target, and variance shapes must match")
    if not torch.isfinite(variance_m2).all() or bool((variance_m2 <= 0).any()):
        raise FloatingPointError("Gaussian NLL requires finite positive variance")
    return 0.5 * (torch.log(variance_m2) + (prediction - target).square() / variance_m2)


def sequence_normalized_event_nll(
    prediction: torch.Tensor,
    target: torch.Tensor,
    variance_m2: torch.Tensor,
    event_mask: torch.Tensor,
    target_available: torch.Tensor | None = None,
) -> torch.Tensor:
    if event_mask.shape != prediction.shape:
        raise ValueError("event mask shape must match prediction")
    valid = event_mask.bool()
    if target_available is not None:
        if target_available.shape != prediction.shape:
            raise ValueError("target availability shape must match prediction")
        valid &= target_available.bool()
    safe_variance = torch.where(valid, variance_m2, torch.ones_like(variance_m2))
    losses = gaussian_nll(prediction, target, safe_variance)
    sequence_sum = (losses * valid).sum(dim=1)
    sequence_count = valid.sum(dim=1)
    available_sequences = sequence_count > 0
    if not bool(available_sequences.any()):
        return prediction.sum() * 0.0
    return (sequence_sum[available_sequences] / sequence_count[available_sequences]).mean()


def indexed_horizon_nll(
    prediction: torch.Tensor,
    event_variance_m2: torch.Tensor,
    horizon_records: list[list[dict[str, Any]]],
    *,
    direct_variances_m2: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return independent-sum and direct-head NLL, sequence/group normalized."""

    independent_sequence = []
    direct_sequence = []
    for batch_index, records in enumerate(horizon_records):
        predicted_sums = []
        targets = []
        independent_variances = []
        groups = []
        for record_index, record in enumerate(records):
            start = int(record["start_position"])
            end = int(record["end_position"])
            if start < 0 or end <= start or end > prediction.shape[1]:
                raise ValueError("horizon index outside padded prediction")
            predicted_sum = prediction[batch_index, start:end].sum().reshape(())
            target = prediction.new_tensor(float(record["target_residual"])).reshape(())
            independent_variance = event_variance_m2[
                batch_index, start:end
            ].sum().reshape(())
            predicted_sums.append(predicted_sum)
            targets.append(target)
            independent_variances.append(independent_variance)
            groups.append(float(record["group"]))
        if predicted_sums:
            predicted_tensor = torch.stack(predicted_sums)
            target_tensor = torch.stack(targets)
            independent_tensor = torch.stack(independent_variances)
            group_tensor = prediction.new_tensor(groups)
            independent_losses = gaussian_nll(
                predicted_tensor, target_tensor, independent_tensor
            )
            independent_sequence.append(
                torch.stack(
                    [
                        independent_losses[group_tensor == group].mean()
                        for group in torch.unique(group_tensor)
                    ]
                ).mean()
            )
            if direct_variances_m2 is not None:
                direct_losses = gaussian_nll(
                    predicted_tensor,
                    target_tensor,
                    direct_variances_m2[batch_index],
                )
                direct_sequence.append(
                    torch.stack(
                        [
                            direct_losses[group_tensor == group].mean()
                            for group in torch.unique(group_tensor)
                        ]
                    ).mean()
                )
    zero = prediction.sum() * 0.0
    independent = (
        torch.stack(independent_sequence).mean() if independent_sequence else zero
    )
    direct = torch.stack(direct_sequence).mean() if direct_sequence else zero
    return independent, direct


def phase7_probabilistic_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    event_variance_m2: torch.Tensor,
    event_mask: torch.Tensor,
    event_horizons: list[list[dict[str, Any]]],
    time_horizons: list[list[dict[str, Any]]],
    weights: ProbabilisticLossWeights,
    *,
    event_direct_variances_m2: list[torch.Tensor] | None = None,
    time_direct_variances_m2: list[torch.Tensor] | None = None,
    target_available: torch.Tensor | None = None,
) -> ProbabilisticLossResult:
    event = sequence_normalized_event_nll(
        prediction,
        target,
        event_variance_m2,
        event_mask,
        target_available,
    )
    event_horizon, event_direct = indexed_horizon_nll(
        prediction,
        event_variance_m2,
        event_horizons,
        direct_variances_m2=event_direct_variances_m2,
    )
    time_horizon, time_direct = indexed_horizon_nll(
        prediction,
        event_variance_m2,
        time_horizons,
        direct_variances_m2=time_direct_variances_m2,
    )
    direct = 0.5 * (event_direct + time_direct)
    total = (
        weights.event * event
        + weights.event_horizon * event_horizon
        + weights.time_horizon * time_horizon
        + weights.direct_horizon * direct
    )
    return ProbabilisticLossResult(total, event, event_horizon, time_horizon, direct)
