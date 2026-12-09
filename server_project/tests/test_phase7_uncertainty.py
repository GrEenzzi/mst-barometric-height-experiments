import inspect

import numpy as np
import pytest
import torch

from barofusion.calibration.variance_calibration import (
    fit_horizon_scales,
    fit_variance_scale,
)
from barofusion.models.event_residual_model import EventResidualMeanModel
from barofusion.models.uncertainty_heads import (
    EventResidualUncertaintyModel,
    PositiveVarianceTransform,
)
from barofusion.training.probabilistic_losses import (
    ProbabilisticLossWeights,
    gaussian_nll,
    phase7_probabilistic_loss,
    sequence_normalized_event_nll,
)
from barofusion.training.probabilistic_trainer import Phase7Trainer


def model(variance_type="heteroscedastic", variant="barometer_mlp"):
    mean = EventResidualMeanModel(
        event_feature_dim=13,
        variant=variant,
        imu_channels=(4,),
        imu_dropout=0.0,
        barometer_hidden=4,
        event_gru_hidden=4,
        head_hidden=4,
    )
    return EventResidualUncertaintyModel(
        mean,
        variance_type=variance_type,
        variance_hidden=4,
        horizon_hidden=4,
        sigma_min_m=0.02,
    )


def inputs(device="cpu"):
    torch.manual_seed(4)
    return {
        "imu_values": torch.randn(1, 4, 5, 6, device=device),
        "imu_mask": torch.ones(1, 4, 5, 6, dtype=torch.bool, device=device),
        "event_features": torch.randn(1, 4, 13, device=device),
        "event_mask": torch.tensor([[True, True, True, False]], device=device),
    }


def test_variance_positive_finite_and_has_m2_floor():
    output = model()(**inputs())
    assert torch.all(output.event_variance_m2[:, :3] >= 0.02**2)
    assert torch.isfinite(output.event_variance_m2).all()
    assert output.event_variance_m2.shape == output.residual_mean.shape


def test_nan_inf_variance_input_is_explicitly_rejected():
    transform = PositiveVarianceTransform()
    with pytest.raises(FloatingPointError):
        transform(torch.tensor([float("nan")]))
    with pytest.raises(FloatingPointError):
        transform(torch.tensor([float("inf")]))


def test_gaussian_nll_formula():
    prediction = torch.tensor([1.0])
    target = torch.tensor([0.0])
    variance = torch.tensor([2.0])
    assert torch.allclose(
        gaussian_nll(prediction, target, variance),
        torch.tensor([0.5 * (np.log(2.0) + 0.5)], dtype=torch.float32),
    )


def test_padding_and_unavailable_target_do_not_enter_nll():
    prediction = torch.tensor([[1.0, 999.0, 999.0]])
    target = torch.tensor([[0.0, -999.0, -999.0]])
    variance = torch.ones_like(prediction)
    mask = torch.tensor([[True, True, False]])
    available = torch.tensor([[True, False, True]])
    assert torch.allclose(
        sequence_normalized_event_nll(
            prediction, target, variance, mask, available
        ),
        torch.tensor(0.5),
    )


def test_horizon_mean_and_independent_variance_accumulate_correctly():
    prediction = torch.tensor([[0.1, 0.2, 0.3]])
    target = prediction.clone()
    variance = torch.tensor([[1.0, 2.0, 3.0]])
    records = [[{"start_position": 0, "end_position": 2, "group": 2, "target_residual": 0.3}]]
    result = phase7_probabilistic_loss(
        prediction,
        target,
        variance,
        torch.ones_like(prediction, dtype=torch.bool),
        records,
        [],
        ProbabilisticLossWeights(event=0.0, event_horizon=1.0, time_horizon=0.0, direct_horizon=0.0),
    )
    assert torch.allclose(result.event_horizon, 0.5 * torch.log(torch.tensor(3.0)))


def test_calibration_only_accepts_validation_and_does_not_change_mean():
    mean = np.array([0.1, -0.2])
    calibration = fit_variance_scale(
        [1.0, 2.0],
        [1.0, 1.0],
        split_role="validation",
        validation_sequences=["v1"],
        split_hash="hash",
        fitting_code_commit="commit",
    )
    before = mean.copy()
    assert np.all(calibration.apply([1.0, 1.0]) > 0)
    assert np.array_equal(mean, before)
    with pytest.raises(PermissionError):
        fit_variance_scale(
            [1.0], [1.0], split_role="test", validation_sequences=["t"], split_hash="hash", fitting_code_commit="commit"
        )


def test_horizon_specific_alpha_is_separate_and_validation_only():
    rows = [
        {"horizon_family": "event_count", "horizon": 2, "error_m": 1.0, "variance_m2": 1.0},
        {"horizon_family": "event_count", "horizon": 4, "error_m": 2.0, "variance_m2": 1.0},
    ]
    fit = fit_horizon_scales(rows, split_role="validation", validation_sequences=["v"], split_hash="h", fitting_code_commit="c")
    assert fit[("event_count", 2.0)].alpha == pytest.approx(1.0)
    assert fit[("event_count", 4.0)].alpha == pytest.approx(4.0)
    with pytest.raises(PermissionError):
        fit_horizon_scales(rows, split_role="test", validation_sequences=["t"], split_hash="h", fitting_code_commit="c")


def test_direct_horizon_head_does_not_read_future_input():
    network = model()
    batch = inputs()
    first = network(**batch)
    records = [[{"start_position": 0, "end_position": 2, "group": 2}]]
    first_variance = network.direct_horizon_variances(first.event_representation, records, family_index=0)[0]
    changed = {key: value.clone() for key, value in batch.items()}
    changed["event_features"][:, 2:] = 1e6
    second = network(**changed)
    second_variance = network.direct_horizon_variances(second.event_representation, records, family_index=0)[0]
    assert torch.allclose(first_variance, second_variance, atol=1e-6)


@pytest.mark.parametrize("variance_type", ["fixed", "heteroscedastic"])
def test_fixed_and_heteroscedastic_cpu_inference(variance_type):
    output = model(variance_type)(**inputs())
    assert output.residual_mean.device.type == "cpu"


def test_checkpoint_resume_preserves_variance_head(tmp_path):
    network = model()
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)
    trainer = Phase7Trainer(
        network,
        optimizer,
        device=torch.device("cpu"),
        loss_weights=ProbabilisticLossWeights(),
        output_dir=tmp_path,
        provenance={"unit": True},
        strategy="joint_scratch",
    )
    trainer.save_checkpoint(tmp_path / "checkpoint.pt", 0)
    expected = {key: value.clone() for key, value in network.variance_head.state_dict().items()}
    restored_network = model()
    restored = Phase7Trainer(
        restored_network,
        torch.optim.AdamW(restored_network.parameters(), lr=1e-3),
        device=torch.device("cpu"),
        loss_weights=ProbabilisticLossWeights(),
        output_dir=tmp_path / "restored",
        provenance={"unit": True},
        strategy="joint_scratch",
    )
    restored.resume(tmp_path / "checkpoint.pt")
    for key, value in restored_network.variance_head.state_dict().items():
        assert torch.equal(value, expected[key])


def test_zero_imu_changes_only_imu_content_not_mask_features_or_targets():
    batch = inputs()
    zero = {key: value.clone() for key, value in batch.items()}
    zero["imu_values"].zero_()
    assert torch.equal(batch["imu_mask"], zero["imu_mask"])
    assert torch.equal(batch["event_features"], zero["event_features"])
    assert torch.equal(batch["event_mask"], zero["event_mask"])


def test_trainer_fit_api_cannot_accept_test_labels_or_loader():
    parameters = inspect.signature(Phase7Trainer.fit).parameters
    assert "test_loader" not in parameters
    assert "test_labels" not in parameters
