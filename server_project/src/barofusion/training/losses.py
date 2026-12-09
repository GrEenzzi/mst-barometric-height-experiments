"""Sequence-normalized robust losses for Phase 6 residual mean learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Phase6LossWeights:
    event: float = 1.0
    event_horizon: float = 0.5
    time_horizon: float = 0.5
    huber_delta_m: float = 0.1


@dataclass(frozen=True)
class Phase6LossResult:
    total: torch.Tensor
    event: torch.Tensor
    event_horizon: torch.Tensor
    time_horizon: torch.Tensor


def _huber(error: torch.Tensor, delta: float) -> torch.Tensor:
    target = torch.zeros_like(error)
    return torch.nn.functional.huber_loss(
        error, target, reduction="none", delta=delta
    )


def sequence_normalized_event_huber(
    prediction: torch.Tensor,
    target: torch.Tensor,
    event_mask: torch.Tensor,
    *,
    delta: float,
) -> torch.Tensor:
    """Average within each sequence, then average sequences equally."""

    if prediction.shape != target.shape or prediction.shape != event_mask.shape:
        raise ValueError("event prediction/target/mask shapes must match")
    losses = _huber(prediction - target, delta)
    sequence_sum = (losses * event_mask).sum(dim=1)
    sequence_count = event_mask.sum(dim=1).clamp_min(1)
    return (sequence_sum / sequence_count).mean()


def indexed_horizon_huber(
    prediction: torch.Tensor,
    horizon_records: list[list[dict[str, Any]]],
    *,
    delta: float,
) -> torch.Tensor:
    """Equalize sequence and horizon-type contribution despite overlap."""

    sequence_losses = []
    for batch_index, records in enumerate(horizon_records):
        grouped: dict[float, list[torch.Tensor]] = {}
        for record in records:
            start = int(record["start_position"])
            end = int(record["end_position"])
            if start < 0 or end <= start or end > prediction.shape[1]:
                raise ValueError("horizon index outside padded prediction")
            predicted_sum = prediction[batch_index, start:end].sum()
            target = prediction.new_tensor(float(record["target_residual"]))
            loss = _huber(predicted_sum - target, delta)
            grouped.setdefault(float(record["group"]), []).append(loss)
        if not grouped:
            continue
        group_means = [torch.stack(values).mean() for values in grouped.values()]
        sequence_losses.append(torch.stack(group_means).mean())
    if not sequence_losses:
        return prediction.sum() * 0.0
    return torch.stack(sequence_losses).mean()


def phase6_residual_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    event_mask: torch.Tensor,
    event_horizons: list[list[dict[str, Any]]],
    time_horizons: list[list[dict[str, Any]]],
    weights: Phase6LossWeights,
) -> Phase6LossResult:
    event = sequence_normalized_event_huber(
        prediction, target, event_mask, delta=weights.huber_delta_m
    )
    event_horizon = indexed_horizon_huber(
        prediction, event_horizons, delta=weights.huber_delta_m
    )
    time_horizon = indexed_horizon_huber(
        prediction, time_horizons, delta=weights.huber_delta_m
    )
    total = (
        weights.event * event
        + weights.event_horizon * event_horizon
        + weights.time_horizon * time_horizon
    )
    return Phase6LossResult(total, event, event_horizon, time_horizon)

