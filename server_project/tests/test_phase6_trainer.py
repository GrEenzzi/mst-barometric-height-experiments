import inspect

import pytest
import torch

from barofusion.models.event_residual_model import EventResidualMeanModel
from barofusion.training.losses import Phase6LossWeights
from barofusion.training.trainer import Phase6Trainer
from barofusion.utils.reproducibility import seed_everything


def tiny_model():
    return EventResidualMeanModel(
        event_feature_dim=13,
        variant="barometer_mlp",
        imu_channels=(4,),
        imu_dropout=0.0,
        barometer_hidden=4,
        event_gru_hidden=4,
        head_hidden=4,
    )


def batch():
    return {
        "imu_values": torch.zeros(1, 3, 2, 6),
        "imu_mask": torch.ones(1, 3, 2, 6, dtype=torch.bool),
        "event_features": torch.arange(39, dtype=torch.float32).reshape(1, 3, 13) / 39,
        "event_mask": torch.ones(1, 3, dtype=torch.bool),
        "physical_delta_height": torch.zeros(1, 3),
        "reference_delta_height": torch.tensor([[0.1, -0.2, 0.3]]),
        "target_residual": torch.tensor([[0.1, -0.2, 0.3]]),
        "delta_t_s": torch.ones(1, 3),
        "timestamp_s": torch.arange(3, dtype=torch.float64).reshape(1, 3),
        "event_index": torch.arange(1, 4).reshape(1, 3),
        "pressure_anomaly_flag": torch.zeros(1, 3, dtype=torch.bool),
        "event_horizons": [[{"start_position": 0, "end_position": 2, "group": 2, "target_residual": -0.1}]],
        "time_horizons": [[{"start_position": 0, "end_position": 3, "group": 2.0, "target_residual": 0.2}]],
        "sequence_id": ["sequence"],
        "quality_flags": [["ok", "ok", "ok"]],
    }


def make_trainer(path, *, seed):
    seed_everything(seed)
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = Phase6Trainer(
        model,
        optimizer,
        device=torch.device("cpu"),
        loss_weights=Phase6LossWeights(),
        output_dir=path,
        provenance={"unit_test": True},
    )
    return trainer


def test_checkpoint_resume_matches_uninterrupted_epoch_boundary(tmp_path):
    uninterrupted = make_trainer(tmp_path / "continuous", seed=13)
    uninterrupted.fit([batch()], [batch()], max_epochs=2, patience=10)
    expected = {
        key: value.detach().clone()
        for key, value in uninterrupted.model.state_dict().items()
    }

    first = make_trainer(tmp_path / "resumed", seed=13)
    first.fit([batch()], [batch()], max_epochs=1, patience=10)
    resumed = make_trainer(tmp_path / "resumed", seed=999)
    resumed.resume(tmp_path / "resumed/last_checkpoint.pt")
    resumed.fit([batch()], [batch()], max_epochs=2, patience=10)
    for key, value in resumed.model.state_dict().items():
        assert torch.equal(value, expected[key])


def test_early_stopping_api_accepts_no_test_loader_or_labels():
    signature = inspect.signature(Phase6Trainer.fit)
    assert "test_loader" not in signature.parameters
    assert "test_labels" not in signature.parameters


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_checkpoint_can_restore_cpu_and_cuda_rng_state(tmp_path):
    seed_everything(17)
    model = tiny_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = Phase6Trainer(
        model,
        optimizer,
        device=torch.device("cuda"),
        loss_weights=Phase6LossWeights(),
        output_dir=tmp_path,
        provenance={"unit_test": True},
    )
    trainer.save_checkpoint(tmp_path / "gpu.pt", epoch=0)
    # Optimizer parameters must correspond to the trainer model in normal use;
    # RNG restoration occurs after both state dicts load, so use a matching pair.
    restored_model = tiny_model()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored = Phase6Trainer(
        restored_model,
        restored_optimizer,
        device=torch.device("cuda"),
        loss_weights=Phase6LossWeights(),
        output_dir=tmp_path / "restored",
        provenance={"unit_test": True},
    )
    restored.resume(tmp_path / "gpu.pt")
    assert restored.start_epoch == 1
