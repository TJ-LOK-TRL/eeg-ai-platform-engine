# src/models/nn/architectures/eegnet_architecture.py
"""
EEGNet (Lawhern et al. 2018), reference github.com/vlawhern/arl-eegmodels (EEGModels.py).

Max-norm constraints as in the reference: 1 on each depthwise spatial filter, norm_rate on each
classifier unit, applied to the stored weights before every forward pass (projection after every
optimizer update, as Keras constraints do). Keras conventions of the reference: BatchNorm
momentum and eps, glorot_uniform weights and 'same' padding (the extra sample on the right for
even kernels).

Input layout: (batch, 1, n_channels, n_times)  — via CNN2DAdapter.

Block structure:
    Conv2d temporal  kernel=(1, kern_length)   → along TIME axis
    BatchNorm2d
    Conv2d depthwise kernel=(n_channels, 1)    → along CHANNEL axis, groups=F1
    BatchNorm2d → ELU → AvgPool2d(1,4) → Dropout
    Conv2d depthwise kernel=(1, depthwise_kern) → along TIME axis
    Conv2d pointwise kernel=(1,1)
    BatchNorm2d → ELU → AvgPool2d(1,8) → Dropout
    Flatten → Linear(n_classes)

All pool kernels are (1, X) — no input permutation needed.
F2 is an independent hyperparameter (not forced to equal F1*D).
"""

import math
import torch
import torch.nn as nn
from typing import Optional

from src.models.nn.blocks.keras_conventions import (
    KERAS_BATCH_NORM, keras_depthwise_glorot_uniform_,
)
from src.models.nn.blocks.temporal_bn_depthwise import temporal_bn_depthwise

def _renorm_(weight: torch.Tensor, max_norm: float) -> None:
    """Scale each output unit's weights (dim 0) down to an L2 norm of at most max_norm, in place."""
    with torch.no_grad():
        weight.copy_(torch.renorm(weight, p=2, dim=0, maxnorm=max_norm))


class EEGNetArchitecture(nn.Module):
    """
    Official EEGNet (Lawhern et al. 2018).

    Parameters
    ----------
    n_classes : int
    in_channels : int
        Number of EEG channels.
    F1 : int
        Temporal filters (default 8).
    D : int
        Depth multiplier for depthwise conv (default 2).
    F2 : int | None
        Pointwise output filters at end of block3.
        None → F1 * D (paper default, F2=D_internal).
        Set explicitly to decouple from D — e.g. F2=16 with F1=16, D=4
        gives feat_dim=368, matching professor's architecture where
        block2/block3 use F1*D=64 internally but output F2=16.
    kern_length : int
        Temporal conv kernel length (default 64).
    depthwise_kern : int
        Depthwise separable conv kernel length (default 16).
    pool1 : int
        First average pool size along time (default 4).
    pool2 : int
        Second average pool size along time (default 8).
    dropout : float
    norm_rate : float
        Max L2 norm of each classifier unit's weights (default 0.25, as the reference).
    """

    def __init__(
        self,
        n_classes:       int,
        in_channels:     int,
        n_times:         int,
        F1:              int            = 8,
        D:               int            = 2,
        F2:              Optional[int]  = None,
        kern_length:     int            = 64,
        depthwise_kern:  int            = 16,
        pool1:           int            = 4,
        pool2:           int            = 8,
        dropout:         float          = 0.5,
        norm_rate:       float          = 0.25,
    ):
        super().__init__()
        D_internal = F1 * D
        _F2 = F2 if F2 is not None else D_internal  # default: F2=F1*D (paper default)
        self.norm_rate = norm_rate

        # Block 1 - temporal convolution
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kern_length), padding='same', bias=False),
            nn.BatchNorm2d(F1, **KERAS_BATCH_NORM),
        )

        # Block 2 - depthwise spatial + pool (uses F1*D channels internally)
        self.block2 = nn.Sequential(
            nn.Conv2d(F1, D_internal, kernel_size=(in_channels, 1),
                      groups=F1, bias=False),
            nn.BatchNorm2d(D_internal, **KERAS_BATCH_NORM),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool1), stride=(1, pool1)),
            nn.Dropout(dropout),
        )

        # Block 3 - depthwise separable + pool
        # depthwise operates at D_internal channels, pointwise reduces to F2
        self.block3 = nn.Sequential(
            nn.Conv2d(D_internal, D_internal, kernel_size=(1, depthwise_kern),
                      padding='same', groups=D_internal, bias=False),
            nn.Conv2d(D_internal, _F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(_F2, **KERAS_BATCH_NORM),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool2), stride=(1, pool2)),
            nn.Dropout(dropout),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_channels, n_times)
            feat_dim = self.extract_features(dummy).shape[1]

        self.feat_dim = feat_dim
        self.classifier = nn.Linear(feat_dim, n_classes)
        self._init_weights(F1)

    def _init_weights(self, F1: int) -> None:
        """Keras defaults of the reference: glorot_uniform weights, zero bias."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        keras_depthwise_glorot_uniform_(self.block2[0].weight, groups=F1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Backbone output before classifier.
        Shape: (batch, F2 * reduced_time)
        """
        # block1 (temporal conv + BN) and block2's depthwise conv, computed without the
        # (batch, F1, n_channels, time) intermediate (see temporal_bn_depthwise); same function
        # and parameters as self.block2[0](self.block1(x)).
        temporal, bn, depthwise = self.block1[0], self.block1[1], self.block2[0]
        _renorm_(depthwise.weight, 1.0)
        total_pad = temporal.kernel_size[1] - 1  # 'same': the extra sample on the right
        x = temporal_bn_depthwise(
            x[:, 0], temporal.weight[:, 0, 0, :], depthwise.weight[:, 0, :, 0], bn,
            total_pad // 2, total_pad - total_pad // 2,
        ).unsqueeze(2)
        x = self.block2[1:](x)
        x = self.block3(x)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        _renorm_(self.classifier.weight, self.norm_rate)
        return self.classifier(features)