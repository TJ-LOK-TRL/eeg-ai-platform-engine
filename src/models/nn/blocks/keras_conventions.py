# src/models/nn/blocks/keras_conventions.py
"""
Keras default conventions, for architectures whose reference implementation is in Keras.

    nn.BatchNorm2d(F, **KERAS_BATCH_NORM)    Keras BatchNormalization(): momentum 0.99 on the
                                             running statistics (PyTorch momentum 0.01), eps 1e-3
    keras_glorot_uniform_(conv.weight, ...)  Keras glorot_uniform with Keras' fan computation

Keras computes the fans of a conv kernel as receptive field x input channels and receptive field
x output channels of its own kernel layout. For ordinary convs and dense layers that equals
PyTorch's nn.init.xavier_uniform_. For a DepthwiseConv2D it does not: its kernel is
(kh, kw, in_channels, depth_multiplier), so fan_in = kh * kw * in_channels and
fan_out = kh * kw * depth_multiplier, where PyTorch would use 1 input channel per group.
"""
import math
from typing import Any, Dict

import torch

KERAS_BATCH_NORM: Dict[str, Any] = {'momentum': 0.01, 'eps': 1e-3}


def keras_glorot_uniform_(weight: torch.Tensor, fan_in: int, fan_out: int) -> torch.Tensor:
    """Fill weight from U(-a, a), a = sqrt(6 / (fan_in + fan_out)), in place."""
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        return weight.uniform_(-bound, bound)


def keras_depthwise_glorot_uniform_(weight: torch.Tensor, groups: int) -> torch.Tensor:
    """
    Keras glorot_uniform of a DepthwiseConv2D, for the PyTorch weight of the same layer
    (groups * depth_multiplier, 1, kh, kw) with groups = the input channels.
    """
    receptive_field = weight.shape[2] * weight.shape[3]
    depth_multiplier = weight.shape[0] // groups
    return keras_glorot_uniform_(weight, receptive_field * groups, receptive_field * depth_multiplier)
