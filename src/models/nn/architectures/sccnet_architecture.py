# src/models/nn/architectures/sccnet_architecture.py
"""
SCCNet (Wei, Koike-Akino & Wang 2019, "Spatial component-wise convolutional network (SCCNet)
for motor-imagery EEG classification"), following the authors' PyTorch implementation
(github.com/CECNL/EEG-KD, models/sccnet.py).

Input layout: (batch, 1, n_channels, n_times)  - via CNN2DAdapter.

    Conv2d spatial          kernel=(n_channels, 1), n_spatial filters      -> spatial components
    BatchNorm2d
    Conv2d spatio-temporal  n_spatial -> n_smooth, kernel=(1, 0.1 s), zero padding 0.05 s per side
    BatchNorm2d -> square -> Dropout
    AvgPool                 kernel=(1, 0.5 s), stride=(1, 0.1 s)
    log -> Linear(n_classes)

The spatio-temporal conv takes the spatial components as input channels, which is the paper's
(n_spatial, 12) kernel over the permuted tensor. Temporal kernels are defined in seconds (the paper
uses 12 and 62 samples at 125 Hz), so they cover the same time span at any sampling rate. The
reference takes the log without an offset; log_eps only guards against an all-zero window.
"""

import math

import torch
import torch.nn as nn


class SCCNetArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes, in_channels, n_times : int
    sfreq : float
        Sampling rate, used to turn the 0.1 s kernel and 0.5 s pooling into samples.
    n_spatial : int
        Spatial components of the first conv (paper: 22).
    n_smooth : int
        Filters of the spatio-temporal conv (paper: 20).
    dropout : float
    log_eps : float
        Added before the log to keep it finite.
    """

    def __init__(
        self,
        n_classes:   int,
        in_channels: int,
        n_times:     int,
        sfreq:       float,
        n_spatial:   int   = 22,
        n_smooth:    int   = 20,
        dropout:     float = 0.5,
        log_eps:     float = 1e-6,
    ):
        super().__init__()
        conv_len = max(1, math.floor(sfreq * 0.1))
        pool_len = max(1, math.floor(sfreq * 0.5))
        if n_times < pool_len:
            # short trials: shrink both windows by the same factor
            scale    = n_times / pool_len
            conv_len = max(1, math.floor(conv_len * scale))
            pool_len = max(1, math.floor(pool_len * scale))
        self.log_eps = log_eps

        self.spatial_conv = nn.Conv2d(1, n_spatial, (in_channels, 1))
        self.spatial_bn   = nn.BatchNorm2d(n_spatial)
        self.filt_conv    = nn.Conv2d(n_spatial, n_smooth, (1, conv_len), padding=(0, conv_len // 2))
        self.filt_bn      = nn.BatchNorm2d(n_smooth)
        self.dropout      = nn.Dropout(dropout)
        self.pool         = nn.AvgPool2d((1, pool_len), stride=(1, conv_len))

        with torch.no_grad():
            feat_dim = self.extract_features(torch.zeros(1, 1, in_channels, n_times)).shape[1]
        self.classifier = nn.Linear(feat_dim, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Log band-power-like features. Shape: (batch, n_smooth * n_windows)."""
        x = self.spatial_bn(self.spatial_conv(x))           # (batch, n_spatial, 1, n_times)
        x = self.filt_bn(self.filt_conv(x))                 # (batch, n_smooth, 1, n_times + 1 for even kernels)
        x = self.pool(self.dropout(x.square()))
        return torch.log(x + self.log_eps).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
