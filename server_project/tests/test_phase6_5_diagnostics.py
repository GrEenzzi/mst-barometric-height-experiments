from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from barofusion.datasets.sequence_dataset import (
    ADVIOSequenceDataset,
    PHASE6_EVENT_FEATURE_NAMES,
    _retarget_imu_content,
    build_causal_event_features,
)
from barofusion.models.event_residual_model import EventResidualMeanModel
from barofusion.preprocessing.normalization import FeatureStatistic, NormalizerState


def _normalizer() -> NormalizerState:
    return NormalizerState(
        group_column="sequence_id",
        train_groups=("train",),
        statistics={
            name: FeatureStatistic(0.0, 1.0, 3)
            for name in (
                "relative_log_pressure",
                "pressure_derivative_pa_s",
                "delta_t_s",
            )
        },
        fit_event_row_count=3,
        fit_imu_row_count=3,
        uses_absolute_pressure_statistic=False,
        state_hash="train-only",
    )


def _feature_frame() -> pd.DataFrame:
    pressure = np.array([100000.0, 99999.0, 99998.0, 99997.0])
    return pd.DataFrame(
        {
            "sequence_id": "arbitrary-metadata-only",
            "baro_event_index": [1, 2, 3, 4],
            "pressure_pa": pressure,
            "previous_pressure_pa": pressure + 1.0,
            "delta_t_s": [1.0, 1.1, 0.9, 1.0],
            "pressure_derivative_pa_s": [-1.0, -0.9, -1.1, -1.0],
            "relative_log_pressure": np.log(pressure / pressure[0]),
            "physical_delta_height_m": [0.08, 0.08, 0.09, 0.08],
            "sequence_elapsed_time_s": [1.0, 2.1, 3.0, 4.0],
            "pressure_anomaly_flag": False,
            "pressure_valid": True,
            "has_complete_imu_interval": True,
        }
    )


def _intervals(base: float, lengths: tuple[int, ...]):
    values = [np.full((length, 6), base + i, np.float32) for i, length in enumerate(lengths)]
    masks = [np.ones_like(value, dtype=bool) for value in values]
    return values, masks


def _diagnostic_dataset(mode: str) -> ADVIOSequenceDataset:
    dataset = ADVIOSequenceDataset.__new__(ADVIOSequenceDataset)
    dataset.imu_mode = mode
    dataset.imu_transform_seed = 260730
    dataset.sequence_ids = ["sequence-a", "sequence-b"]
    source = {
        "sequence-a": _intervals(10.0, (2, 3, 4)),
        "sequence-b": _intervals(90.0, (5, 2, 3, 4)),
    }
    dataset._real_intervals = lambda sequence: source[sequence]
    return dataset


def _model(variant: str) -> EventResidualMeanModel:
    return EventResidualMeanModel(
        event_feature_dim=len(PHASE6_EVENT_FEATURE_NAMES),
        variant=variant,
        imu_channels=(8, 8),
        imu_dropout=0.0,
        barometer_hidden=8,
        event_gru_hidden=8,
        head_hidden=4,
    ).eval()


def test_retargeted_imu_content_preserves_target_mask_and_length():
    source_values, source_masks = _intervals(3.0, (5,))
    target_mask = np.ones((3, 6), dtype=bool)
    target_mask[-1, 4:] = False
    transformed = _retarget_imu_content(
        source_values[0], source_masks[0], target_mask
    )
    assert transformed.shape == target_mask.shape
    assert np.all(transformed[~target_mask] == 0.0)
    assert np.all(transformed[target_mask] != 0.0)


def test_zero_imu_changes_only_values_not_mask_or_event_count():
    values, masks = _intervals(10.0, (2, 3, 4))
    transformed, transformed_masks, sources = _diagnostic_dataset(
        "zero"
    )._transform_intervals("sequence-a", values, masks)
    assert len(transformed) == len(values)
    assert sources == ["sequence-a"] * len(values)
    for new, old_mask, new_mask in zip(
        transformed, masks, transformed_masks, strict=True
    ):
        assert new.shape == old_mask.shape
        assert np.array_equal(new_mask, old_mask)
        assert not np.any(new)


def test_within_sequence_shuffle_never_changes_source_sequence_or_masks():
    values, masks = _intervals(10.0, (2, 3, 4))
    transformed, transformed_masks, sources = _diagnostic_dataset(
        "shuffle_within_sequence"
    )._transform_intervals("sequence-a", values, masks)
    assert sources == ["sequence-a"] * len(values)
    assert all(
        np.array_equal(before, after)
        for before, after in zip(masks, transformed_masks, strict=True)
    )
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(values, transformed, strict=True)
    )


def test_across_sequence_shuffle_uses_only_another_allowed_sequence():
    values, masks = _intervals(10.0, (2, 3, 4))
    transformed, transformed_masks, sources = _diagnostic_dataset(
        "shuffle_across_sequences"
    )._transform_intervals("sequence-a", values, masks)
    assert set(sources) == {"sequence-b"}
    assert set(sources) <= {"sequence-a", "sequence-b"}
    assert all(
        np.array_equal(before, after)
        for before, after in zip(masks, transformed_masks, strict=True)
    )
    assert all(np.nanmean(item) > 80.0 for item in transformed)


def test_sequence_identity_and_future_values_do_not_enter_causal_features():
    frame = _feature_frame()
    baseline = build_causal_event_features(frame, _normalizer())
    renamed = frame.copy()
    renamed["sequence_id"] = "different-sequence"
    assert np.array_equal(baseline, build_causal_event_features(renamed, _normalizer()))
    future = frame.copy()
    future.loc[3, ["pressure_pa", "sequence_elapsed_time_s"]] = [50000.0, 900.0]
    changed = build_causal_event_features(future, _normalizer())
    assert np.array_equal(baseline[:3], changed[:3])
    assert _normalizer().uses_absolute_pressure_statistic is False


def test_horizon_targets_and_endpoint_metadata_are_not_model_features():
    forbidden = {"target_residual", "reference_delta_height", "end_event_index"}
    assert forbidden.isdisjoint(PHASE6_EVENT_FEATURE_NAMES)


def test_barometer_gru_ignores_imu_and_imu_only_ignores_event_features():
    torch.manual_seed(3)
    values = torch.randn(2, 4, 7, 6)
    masks = torch.ones_like(values, dtype=torch.bool)
    features = torch.randn(2, 4, len(PHASE6_EVENT_FEATURE_NAMES))
    event_mask = torch.ones(2, 4, dtype=torch.bool)
    barometer = _model("barometer_gru")
    first = barometer(
        imu_values=values,
        imu_mask=masks,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean
    second = barometer(
        imu_values=values * 1e6,
        imu_mask=~masks,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean
    assert torch.allclose(first, second)
    imu_only = _model("imu_only")
    first = imu_only(
        imu_values=values,
        imu_mask=masks,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean
    second = imu_only(
        imu_values=values,
        imu_mask=masks,
        event_features=features * 1e6,
        event_mask=event_mask,
    ).residual_mean
    assert torch.allclose(first, second)
