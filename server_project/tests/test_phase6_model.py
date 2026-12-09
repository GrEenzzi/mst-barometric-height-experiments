import inspect
import os

import numpy as np
import pandas as pd
import pytest
import torch

from barofusion.datasets.sequence_dataset import build_causal_event_features
from barofusion.models.event_residual_model import (
    EventResidualMeanModel,
    combine_physics_and_residual,
)
from barofusion.preprocessing.imu_intervals import locate_imu_interval
from barofusion.preprocessing.normalization import (
    FeatureStatistic,
    NormalizerState,
)


def model(variant="full", device="cpu"):
    result = EventResidualMeanModel(
        event_feature_dim=13,
        variant=variant,
        imu_channels=(8, 8),
        imu_kernel_size=3,
        imu_dropout=0.0,
        barometer_hidden=8,
        event_gru_hidden=8,
        head_hidden=4,
    )
    return result.to(device).eval()


def inputs(batch=2, events=4, samples=7, device="cpu"):
    torch.manual_seed(4)
    values = torch.randn(batch, events, samples, 6, device=device)
    mask = torch.ones_like(values, dtype=torch.bool)
    features = torch.randn(batch, events, 13, device=device)
    event_mask = torch.ones(batch, events, dtype=torch.bool, device=device)
    return values, mask, features, event_mask


def test_causal_imu_interval_excludes_samples_after_current_event():
    imu = pd.DataFrame(
        {
            "timestamp_s": [0.5, 1.0, 1.5, 2.0, 2.5],
            "acc_valid": True,
            "gyro_valid": True,
        }
    )
    interval = locate_imu_interval(imu, 1.0, 2.0)
    selected = imu.iloc[interval.start_index : interval.end_index]
    assert selected["timestamp_s"].max() <= 2.0
    assert 2.5 not in selected["timestamp_s"].tolist()


def test_event_gru_resets_between_sequences():
    network = model("full")
    values, mask, features, event_mask = inputs(batch=2)
    together = network(
        imu_values=values,
        imu_mask=mask,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean
    separate = []
    for index in range(2):
        separate.append(
            network(
                imu_values=values[index : index + 1],
                imu_mask=mask[index : index + 1],
                event_features=features[index : index + 1],
                event_mask=event_mask[index : index + 1],
            ).residual_mean
        )
    assert torch.allclose(together, torch.cat(separate), atol=1e-6)


def test_masked_padding_values_do_not_change_prediction():
    network = model("full")
    values, mask, features, event_mask = inputs(batch=1)
    mask[:, :, -2:] = False
    first = network(
        imu_values=values,
        imu_mask=mask,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean
    changed = values.clone()
    changed[:, :, -2:] = 1e8
    second = network(
        imu_values=changed,
        imu_mask=mask,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean
    assert torch.allclose(first, second, atol=1e-6)


def normalizer():
    statistics = {
        name: FeatureStatistic(0.0, 1.0, 3)
        for name in (
            "relative_log_pressure",
            "pressure_derivative_pa_s",
            "delta_t_s",
        )
    }
    return NormalizerState(
        group_column="sequence_id",
        train_groups=("train",),
        statistics=statistics,
        fit_event_row_count=3,
        fit_imu_row_count=3,
        uses_absolute_pressure_statistic=False,
        state_hash="unit",
    )


def feature_frame():
    pressure = np.array([100000.0, 99999.0, 99997.5])
    previous = np.array([100001.0, 100000.0, 99999.0])
    return pd.DataFrame(
        {
            "baro_event_index": [1, 2, 3],
            "pressure_pa": pressure,
            "previous_pressure_pa": previous,
            "delta_t_s": [1.0, 1.1, 0.9],
            "pressure_derivative_pa_s": (pressure - previous)
            / np.array([1.0, 1.1, 0.9]),
            "relative_log_pressure": np.log(pressure / pressure[0]),
            "physical_delta_height_m": [0.08, 0.08, 0.12],
            "sequence_elapsed_time_s": [1.0, 2.1, 3.0],
            "pressure_anomaly_flag": False,
            "pressure_valid": True,
            "has_complete_imu_interval": True,
            "reference_delta_height_m": [100.0, 200.0, 300.0],
            "residual_target_m": [9.0, 8.0, 7.0],
        }
    )


def test_targets_and_future_pressure_do_not_enter_causal_features():
    frame = feature_frame()
    first = build_causal_event_features(frame, normalizer())
    modified_targets = frame.copy()
    modified_targets[["reference_delta_height_m", "residual_target_m"]] = -99999.0
    assert np.array_equal(
        first, build_causal_event_features(modified_targets, normalizer())
    )
    changed_future = frame.copy()
    changed_future.loc[2, "pressure_pa"] = 50000.0
    changed = build_causal_event_features(changed_future, normalizer())
    assert np.array_equal(first[:2], changed[:2])


def test_model_outputs_mean_only_and_combines_with_fixed_physics():
    network = model("barometer_mlp")
    values, mask, features, event_mask = inputs(batch=1)
    output = network(
        imu_values=values,
        imu_mask=mask,
        event_features=features,
        event_mask=event_mask,
    )
    assert output.residual_mean.shape == (1, 4)
    assert not hasattr(output, "variance")
    physics = torch.tensor([[1.0, 2.0]])
    residual = torch.tensor([[0.1, -0.2]])
    assert torch.allclose(
        combine_physics_and_residual(physics, residual),
        torch.tensor([[1.1, 1.8]]),
    )
    assert network.parameter_count < 500_000
    parameters = inspect.signature(network.forward).parameters
    assert "target_residual" not in parameters
    assert "sequence_id" not in parameters


def test_deterministic_seed_sets_cublas_workspace(monkeypatch):
    from barofusion.utils.reproducibility import seed_everything

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    seed_everything(7, deterministic=True)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_and_gpu_inference_shapes_match():
    cpu = model("full")
    gpu = model("full", "cuda")
    gpu.load_state_dict(cpu.state_dict())
    values, mask, features, event_mask = inputs(batch=1)
    cpu_shape = cpu(
        imu_values=values,
        imu_mask=mask,
        event_features=features,
        event_mask=event_mask,
    ).residual_mean.shape
    gpu_shape = gpu(
        imu_values=values.cuda(),
        imu_mask=mask.cuda(),
        event_features=features.cuda(),
        event_mask=event_mask.cuda(),
    ).residual_mean.shape
    assert cpu_shape == gpu_shape
