# src/models/nn/blocks/l2_layers.py
"""
Linear and Conv layers with optional per-layer L2 regularisation.

These are drop-in replacements for nn.Linear, nn.Conv1d, nn.Conv2d that expose
an l2_loss() method. The Trainer sums l2_loss() across all modules that have it,
allowing per-layer L2 control independent of the optimizer's global weight_decay.

weight_decay=0.0 → behaves identically to the standard PyTorch layer.
"""

from typing import Tuple, Union

import torch
import torch.nn as nn


class LinearL2(nn.Module):
    """Linear layer with optional L2 regularisation. weight_decay=0.0 → standard Linear."""

    def __init__(self, in_features: int, out_features: int, weight_decay: float = 0.0):
        super().__init__()
        self.linear       = nn.Linear(in_features, out_features)
        self.weight_decay = weight_decay

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
    
    def out_dim(self, in_dim: int) -> int:
        return self.linear.out_features

    def l2_loss(self) -> torch.Tensor:
        return self.weight_decay * torch.sum(self.linear.weight ** 2)


class Conv1dL2(nn.Module):
    """Conv1d with optional L2 regularisation. weight_decay=0.0 → standard Conv1d."""

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int,
        stride:       int = 1,
        padding:      int = 0,
        dilation:     int = 1,
        groups:       int = 1,
        weight_decay: float = 0.0,
        bias:         bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias,
        )
        self.weight_decay = weight_decay

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)
    
    def out_dim(self, in_dim: int) -> int:
        return self.conv.out_channels

    def l2_loss(self) -> torch.Tensor:
        return self.weight_decay * torch.sum(self.conv.weight ** 2)


class Conv2dL2(nn.Module):
    """Conv2d with optional L2 regularisation. weight_decay=0.0 → standard Conv2d."""

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  Union[int, Tuple[int, int]],
        stride:       int = 1,
        padding:      Union[int, Tuple[int, int], str] = 0,
        dilation:     int = 1,
        groups:       int = 1,
        weight_decay: float = 0.0,
        bias:         bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias,
        )
        self.weight_decay = weight_decay

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)
    
    def out_dim(self, in_dim: int) -> int:
        return self.conv.out_channels

    def l2_loss(self) -> torch.Tensor:
        return self.weight_decay * torch.sum(self.conv.weight ** 2)

