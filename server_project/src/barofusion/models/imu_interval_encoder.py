"""Masked causal TCN encoder for native-rate IMU intervals."""

from __future__ import annotations

import torch
from torch import nn


class CausalConv1d(nn.Module):
    """One-dimensional convolution with left-only temporal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = nn.functional.pad(values, (self.left_padding, 0))
        return self.conv(values)


class IMUIntervalEncoder(nn.Module):
    """Encode each `(previous_pressure, current_pressure]` IMU interval.

    Input shape is `[batch, events, samples, 6]`. Right-padded samples are
    removed before every convolution and masked pooling, so their numerical
    value cannot affect an output.
    """

    def __init__(
        self,
        *,
        input_channels: int = 6,
        channels: tuple[int, ...] = (32, 48, 64),
        kernel_size: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        layers = []
        current = input_channels
        for index, output in enumerate(channels):
            layers.append(
                nn.ModuleDict(
                    {
                        "conv": CausalConv1d(
                            current,
                            output,
                            kernel_size=kernel_size,
                            dilation=2**index,
                        ),
                        "norm": nn.GroupNorm(1, output),
                        "dropout": nn.Dropout(dropout),
                    }
                )
            )
            current = output
        self.layers = nn.ModuleList(layers)
        self.output_dim = current * 2

    def forward(
        self, values: torch.Tensor, channel_mask: torch.Tensor
    ) -> torch.Tensor:
        if values.ndim != 4 or values.shape[-1] != 6:
            raise ValueError("IMU values must have shape [B,E,T,6]")
        if channel_mask.shape != values.shape:
            raise ValueError("IMU channel mask must match values")
        batch, events, samples, channels = values.shape
        sample_mask = channel_mask.any(dim=-1)
        flattened_mask = sample_mask.reshape(batch * events, samples)
        x = values.masked_fill(~channel_mask, 0.0)
        x = x.reshape(batch * events, samples, channels).transpose(1, 2)
        temporal_mask = flattened_mask[:, None, :].to(dtype=x.dtype)
        x = x * temporal_mask
        for layer in self.layers:
            x = layer["conv"](x)
            x = nn.functional.silu(layer["norm"](x))
            x = layer["dropout"](x)
            x = x * temporal_mask
        count = temporal_mask.sum(dim=-1).clamp_min(1.0)
        mean = (x * temporal_mask).sum(dim=-1) / count
        negative = torch.finfo(x.dtype).min
        maximum = x.masked_fill(~flattened_mask[:, None, :], negative).amax(dim=-1)
        maximum = torch.where(
            flattened_mask.any(dim=-1, keepdim=True),
            maximum,
            torch.zeros_like(maximum),
        )
        encoded = torch.cat([mean, maximum], dim=-1)
        return encoded.reshape(batch, events, self.output_dim)

