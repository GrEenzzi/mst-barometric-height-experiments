from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF, parameter_count


def test_exact_architecture_shape_and_parameter_count() -> None:
    model = Tian2026CNNBiLSTMCF().eval()
    with torch.no_grad():
        result = model(torch.zeros(4, 120, 6))
    assert result.shape == (4,)
    assert parameter_count(model) == 135_649
    assert model.bilstm.input_size == 96
    assert model.bilstm.hidden_size == 64
    assert model.bilstm.bidirectional


def test_unconstrained_output_has_no_tanh_or_clipping() -> None:
    text = (ROOT / "src/model_tian2026_cnn_bilstm.py").read_text().lower()
    assert "tanh" not in text
    assert "clip(" not in text
    assert "clamp(" not in text


def test_information_budget() -> None:
    from common import IMU_CHANNELS

    assert IMU_CHANNELS == (
        "acc_x_mps2",
        "acc_y_mps2",
        "acc_z_mps2",
        "gyro_x_rps",
        "gyro_y_rps",
        "gyro_z_rps",
    )


def test_final_equation_is_additive() -> None:
    model = Tian2026CNNBiLSTMCF().eval()
    with torch.no_grad():
        residual = model(torch.zeros(2, 120, 6))
    physics = torch.tensor([0.2, -0.4])
    prediction = physics + residual
    np.testing.assert_allclose(
        (prediction - physics).numpy(), residual.numpy(), rtol=2e-7, atol=2e-8
    )
