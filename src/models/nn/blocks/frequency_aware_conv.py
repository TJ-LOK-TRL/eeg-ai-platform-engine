# src/models/nn/blocks/frequency_aware_conv.py
from typing import List, Optional

import torch
import torch.nn as nn

from src.models.nn.blocks.l2_layers import Conv2dL2


class FrequencyAwareConvBlock(nn.Module):
    """
    EEGNet-style convolutional block with parallel per-band temporal
    convolutions.

    Input:  (batch, 1, n_channels, n_times)
    Output: (batch, F2_out, reduced_time, 1)
            where F2_out = (5 * F1) * D  — one F1 per band, then depth D

    Parameters
    ----------
    F1 : int
        Temporal filters *per band* (total temporal filters = 5 * F1).
    D : int
        Depth multiplier for the depthwise spatial conv.
    F2 : int | None
        Pointwise filters after depthwise. None → 5 * F1 * D.
    pool_size : int
        Second average pooling kernel size.
    in_chans : int
        Number of EEG channels.
    dropout : float
        Dropout probability.
    weight_decay : float
        Per-layer L2 coefficient.
    sfreq : int
        Sampling frequency in Hz (used to compute band kernel sizes).
    """

    # kernel sizes at sfreq=250 Hz — scaled at init for other sfreqs
    _BAND_KERNELS_250 = [125, 62, 31, 16, 8]  # delta, theta, alpha, beta, gamma

    def __init__(
        self,
        F1:           int   = 8,
        D:            int   = 2,
        F2:           Optional[int] = None,
        pool_size:    int   = 7,
        in_chans:     int   = 22,
        dropout:      float = 0.5,
        weight_decay: float = 0.0,
        sfreq:        int   = 250,
    ):
        super().__init__()
        n_bands  = len(self._BAND_KERNELS_250)
        scale    = sfreq / 250
        kernels  = [max(3, int(k * scale) | 1) for k in self._BAND_KERNELS_250]  # keep odd
        total_F1 = n_bands * F1
        _F2      = F2 if F2 is not None else total_F1 * D

        # Five parallel temporal conv branches
        self.band_convs = nn.ModuleList([
            nn.Sequential(
                Conv2dL2(1, F1, (kern, 1), padding='same', weight_decay=weight_decay),
                nn.BatchNorm2d(F1),
            )
            for kern in kernels
        ])

        # Shared depthwise spatial conv (operates on concatenated 5*F1 maps)
        self.depthwise  = Conv2dL2(total_F1, _F2, (1, in_chans), groups=total_F1, weight_decay=weight_decay)
        self.bn2        = nn.BatchNorm2d(_F2)
        self.activation = nn.ELU()
        self.avgpool1   = nn.AvgPool2d((8, 1))
        self.dropout1   = nn.Dropout(dropout)
        self.conv2      = Conv2dL2(_F2, _F2, (16, 1), padding='same', weight_decay=weight_decay)
        self.bn3        = nn.BatchNorm2d(_F2)
        self.avgpool2   = nn.AvgPool2d((pool_size, 1))
        self.dropout2   = nn.Dropout(dropout)

        self.out_filters = _F2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 1, 3, 2)          # (batch, 1, n_times, n_channels)
        # Parallel band branches → concat along filter dim
        x = torch.cat([branch(x) for branch in self.band_convs], dim=1)  # (batch, 5*F1, n_times, n_chans)
        x = self.bn2(self.depthwise(x))
        x = self.activation(x)
        x = self.dropout1(self.avgpool1(x))
        x = self.bn3(self.conv2(x))
        x = self.activation(x)
        x = self.dropout2(self.avgpool2(x))
        #return x
        return x[:, :, :, 0].permute(0, 2, 1)

    def out_dim(self) -> int:
        return self.out_filters
