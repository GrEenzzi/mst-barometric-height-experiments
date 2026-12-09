import torch

from barofusion.training.losses import (
    Phase6LossWeights,
    indexed_horizon_huber,
    phase6_residual_loss,
    sequence_normalized_event_huber,
)


def test_horizon_accumulation_uses_frozen_start_end_indexes():
    prediction = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    records = [
        [
            {
                "start_position": 1,
                "end_position": 3,
                "group": 2,
                "target_residual": 5.0,
            }
        ]
    ]
    loss = indexed_horizon_huber(prediction, records, delta=1.0)
    assert loss.item() == 0.0


def test_event_count_and_time_duration_losses_remain_distinct():
    prediction = torch.tensor([[1.0, 1.0, 1.0]])
    target = torch.zeros_like(prediction)
    mask = torch.ones_like(prediction, dtype=torch.bool)
    event_records = [[{"start_position": 0, "end_position": 2, "group": 2, "target_residual": 0.0}]]
    time_records = [[{"start_position": 0, "end_position": 3, "group": 2.0, "target_residual": 3.0}]]
    result = phase6_residual_loss(
        prediction,
        target,
        mask,
        event_records,
        time_records,
        Phase6LossWeights(),
    )
    assert result.event_horizon.item() > 0
    assert result.time_horizon.item() == 0


def test_event_loss_equalizes_short_and_long_sequences():
    prediction = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    target = torch.zeros_like(prediction)
    mask = torch.tensor([[True, False, False, False], [True, True, True, True]])
    loss = sequence_normalized_event_huber(
        prediction, target, mask, delta=1.0
    )
    assert torch.isclose(loss, torch.tensor(0.5))


def test_horizon_loss_equalizes_horizon_types_and_sequences():
    prediction = torch.ones((2, 4))
    records = [
        [
            {"start_position": 0, "end_position": 1, "group": 1, "target_residual": 0.0},
            {"start_position": 1, "end_position": 2, "group": 1, "target_residual": 0.0},
            {"start_position": 0, "end_position": 2, "group": 2, "target_residual": 2.0},
        ],
        [
            {"start_position": 0, "end_position": 1, "group": 1, "target_residual": 1.0},
        ],
    ]
    loss = indexed_horizon_huber(prediction, records, delta=1.0)
    assert torch.isclose(loss, torch.tensor(0.125))

