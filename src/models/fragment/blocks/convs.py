# src/models/fragment/blocks/convs.py
from __future__ import annotations

from typing import Optional

import torch.nn as nn

from src.models.fragment.core import AutoBlockBase, InShape
from src.models.nn.architectures.eeg_encoder_architecture import EEGEncoderConvBlock as _EEGEncoderConvBlock
from src.models.nn.blocks.frequency_aware_conv import FrequencyAwareConvBlock as _FrequencyAwareConvBlock
from src.models.nn.blocks.conv_block import ConvBlock as _ConvBlock


class _Reshape(nn.Module):
    """(batch, filters, time, 1) → (batch, time, filters)"""
    def forward(self, x):
        return x[:, :, :, 0].permute(0, 2, 1)


class AutoConvBlock(AutoBlockBase):
    """1-D convolutional block with pooling. in_channels injected from in_shape[0]."""

    def __init__(self, filters: int = 32, kernel_size: int = 25, n_layers: int = 2,
                 dropout: float = 0.3, pool_size: int = 4, weight_decay: float = 0.0):
        self.filters      = filters
        self.kernel_size  = kernel_size
        self.n_layers     = n_layers
        self.dropout      = dropout
        self.pool_size    = pool_size
        self.weight_decay = weight_decay

    def build(self, in_shape: InShape) -> nn.Module:
        return _ConvBlock(
            in_channels=in_shape[0],
            filters=     self.filters,
            kernel_size= self.kernel_size,
            n_layers=    self.n_layers,
            dropout=     self.dropout,
            pool_size=   self.pool_size,
            weight_decay=self.weight_decay,
        )


class AutoEEGEncoderConvBlock(AutoBlockBase):
    """EEGNet-style depthwise separable conv block. in_chans set explicitly."""

    def __init__(self, F1: int = 16, D: int = 2, F2: Optional[int] = None, kern_length: int = 64,
                 pool_size: int = 7, in_chans: int = 22, dropout: float = 0.5, weight_decay: float = 0.0):
        self._kwargs = dict(F1=F1, D=D, F2=F2, kern_length=kern_length,
                            pool_size=pool_size, in_chans=in_chans,
                            dropout=dropout, weight_decay=weight_decay)

    def build(self, in_shape: InShape) -> nn.Module:
        return nn.Sequential(_EEGEncoderConvBlock(**self._kwargs), _Reshape())


class AutoFrequencyAwareConvBlock(AutoBlockBase):
    """Frequency-aware conv block with spectral decomposition. in_chans set explicitly."""

    def __init__(self, F1: int = 8, D: int = 2, pool_size: int = 7, in_chans: int = 22,
                 dropout: float = 0.5, weight_decay: float = 0.0, sfreq: float = 250):
        self._kwargs = dict(F1=F1, D=D, pool_size=pool_size, in_chans=in_chans,
                            dropout=dropout, weight_decay=weight_decay, sfreq=sfreq)

    def build(self, in_shape: InShape) -> nn.Module:
        return _FrequencyAwareConvBlock(**self._kwargs)
