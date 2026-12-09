"""Task-adapted CNN-BiLSTM coarse--fine residual estimator.

This is not an implementation of the complete 3D-IMB-APDR system.  It keeps
the recent paper's lightweight parallel-CNN/BiLSTM idea while matching this
project's six-channel inertial information budget and relative-height target.
"""

from __future__ import annotations

import torch
from torch import nn


class _ConvBranch(nn.Sequential):
    def __init__(self, kernel_size: int) -> None:
        super().__init__(
            nn.Conv1d(6, 32, kernel_size=kernel_size, padding="same"),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )


class Tian2026CNNBiLSTMCF(nn.Module):
    """Predict an unconstrained residual in metres from ``[B, 120, 6]`` IMU."""

    def __init__(self) -> None:
        super().__init__()
        self.branch3 = _ConvBranch(3)
        self.branch5 = _ConvBranch(5)
        self.branch7 = _ConvBranch(7)
        self.conv_dropout = nn.Dropout(0.20)
        self.bilstm = nn.LSTM(
            input_size=96,
            hidden_size=64,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, 1),
        )

    def forward(self, imu: torch.Tensor) -> torch.Tensor:
        if imu.ndim != 3 or tuple(imu.shape[1:]) != (120, 6):
            raise ValueError(f"expected [B,120,6], got {tuple(imu.shape)}")
        channels_first = imu.transpose(1, 2)
        encoded = torch.cat(
            [
                self.branch3(channels_first),
                self.branch5(channels_first),
                self.branch7(channels_first),
            ],
            dim=1,
        )
        encoded = self.conv_dropout(encoded).transpose(1, 2)
        _, (hidden, _) = self.bilstm(encoded)
        representation = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.head(representation).squeeze(-1)


def parameter_count(model: nn.Module | None = None) -> int:
    instance = Tian2026CNNBiLSTMCF() if model is None else model
    return sum(parameter.numel() for parameter in instance.parameters())


if __name__ == "__main__":
    network = Tian2026CNNBiLSTMCF()
    output = network(torch.zeros(2, 120, 6))
    assert output.shape == (2,)
    print(parameter_count(network))
