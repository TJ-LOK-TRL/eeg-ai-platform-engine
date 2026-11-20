# src/models/nn/architectures/eeg_tcnet_architecture.py
"""
EEG-TCNet (Ingolfsson et al. 2020, "EEG-TCNet: An Accurate Temporal Convolutional Network for
Embedded Motor-Imagery Brain-Machine Interfaces"), following the authors' reference implementation.

Input layout: (batch, 1, n_channels, n_times)  - via CNN2DAdapter.

    EEGNet block
        Conv2d temporal   kernel=(1, kern_length), 'same' padding, no bias
        BatchNorm2d
        Conv2d depthwise  kernel=(n_channels, 1), groups=F1, every weight clamped to [-1, 1]
        BatchNorm2d -> ELU -> AvgPool(1, 8) -> Dropout(eegnet_dropout)
        separable Conv2d  depthwise kernel=(1, 16) + pointwise 1x1, F2 -> F2, 'same' padding, no bias
        BatchNorm2d -> ELU -> AvgPool(1, 8) -> Dropout(eegnet_dropout)
    TCN (on the (batch, F2, n_times // 64) sequence)
        residual block, dilation 1:  2 x [causal Conv1d -> BatchNorm1d -> act -> Dropout]
                                     + input (1x1 conv when F2 != tcn_filters) -> act
        residual blocks, dilation 2**i for i = 1 .. tcn_depth - 1: same, identity residual
    Last time step -> Linear(n_classes), max-norm 0.25 per class

Causal padding keeps every TCN output aligned with its input, so the network accepts any input
with at least 64 samples. Weight constraints are applied to the stored weight in place before each
forward pass (projection after every optimizer update, as the reference implementation's Keras
constraints do). Keras conventions of the reference: BatchNorm momentum and eps, glorot_uniform
weights (he_uniform in the TCN convs) and zero biases.

The reference puts max_norm(1.) on the depthwise conv, but after its input permutation the kernel
has shape (1, n_channels, F1, D) and Keras takes the norm over axis 0, which has size 1: the
constraint it actually applies is an element-wise clamp to [-1, 1], reproduced here. The paper does
not mention the constraint. A per-filter L2 max-norm (the EEGNet convention) would compute the same
function, as the BatchNorm that follows removes the filter scale; only the optimization differs.

The temporal conv, its BatchNorm and the depthwise conv are computed together by
temporal_bn_depthwise, without the (batch, F1, n_channels, n_times) intermediate whose BatchNorm
dominated the train step with many electrodes; same function, parameters and running statistics as
the three layers in sequence (rounding-level differences in float32).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.nn.blocks.keras_conventions import (
    KERAS_BATCH_NORM, keras_depthwise_glorot_uniform_,
)
from src.models.nn.blocks.temporal_bn_depthwise import temporal_bn_depthwise


class _ClampedConv2d(nn.Conv2d):
    def __init__(self, *args, max_value: float = 1.0, **kwargs):
        self.max_value = max_value
        super().__init__(*args, **kwargs)

    def constrain_(self) -> None:
        with torch.no_grad():
            self.weight.clamp_(-self.max_value, self.max_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.constrain_()
        return super().forward(x)


class _MaxNormLinear(nn.Linear):
    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.copy_(torch.renorm(self.weight, p=2, dim=0, maxnorm=self.max_norm))
        return super().forward(x)


class _CausalConvUnit(nn.Sequential):
    """Causal Conv1d (left padding only) -> BatchNorm1d -> activation -> Dropout."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        nn.init.kaiming_uniform_(conv.weight)  # Keras he_uniform
        nn.init.zeros_(conv.bias)
        super().__init__(
            nn.ConstantPad1d(((kernel_size - 1) * dilation, 0), 0.0),
            conv,
            nn.BatchNorm1d(out_ch, **KERAS_BATCH_NORM),
            nn.ELU(),
            nn.Dropout(dropout),
        )


class _TCNResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.units = nn.Sequential(
            _CausalConvUnit(in_ch,  out_ch, kernel_size, dilation, dropout),
            _CausalConvUnit(out_ch, out_ch, kernel_size, dilation, dropout),
        )
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        if in_ch != out_ch:  # Keras glorot_uniform, zero bias
            nn.init.xavier_uniform_(self.residual.weight)
            nn.init.zeros_(self.residual.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(self.units(x) + self.residual(x))


class EEGTCNetArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes, in_channels : int
    F1 : int
        Temporal filters of the EEGNet block (paper: 8).
    D : int
        Depth multiplier of the depthwise spatial conv; F2 = F1 * D (paper: 2).
    kern_length : int
        Temporal kernel length of the first conv (paper: 32 at 250 Hz).
    eegnet_dropout : float
        Dropout of the EEGNet block (paper: 0.2).
    tcn_depth : int
        Number of TCN residual blocks (paper: 2).
    tcn_kernel_size : int
        TCN kernel size (paper: 4).
    tcn_filters : int
        TCN filters (paper: 12).
    tcn_dropout : float
        TCN dropout (paper: 0.3).
    """

    def __init__(
        self,
        n_classes:       int,
        in_channels:     int,
        F1:              int   = 8,
        D:               int   = 2,
        kern_length:     int   = 32,
        eegnet_dropout:  float = 0.2,
        tcn_depth:       int   = 2,
        tcn_kernel_size: int   = 4,
        tcn_filters:     int   = 12,
        tcn_dropout:     float = 0.3,
    ):
        super().__init__()
        F2 = F1 * D

        self.eegnet = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_length), padding='same', bias=False),
            nn.BatchNorm2d(F1, **KERAS_BATCH_NORM),
            _ClampedConv2d(F1, F2, (in_channels, 1), groups=F1, bias=False, max_value=1.0),
            nn.BatchNorm2d(F2, **KERAS_BATCH_NORM),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(eegnet_dropout),
            nn.Conv2d(F2, F2, (1, 16), padding='same', groups=F2, bias=False),
            nn.Conv2d(F2, F2, 1, bias=False),
            nn.BatchNorm2d(F2, **KERAS_BATCH_NORM),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(eegnet_dropout),
        )
        self.tcn = nn.Sequential(*[
            _TCNResidualBlock(F2 if i == 0 else tcn_filters, tcn_filters, tcn_kernel_size,
                              2 ** i, tcn_dropout)
            for i in range(tcn_depth)
        ])
        self.classifier = _MaxNormLinear(tcn_filters, n_classes, max_norm=0.25)
        # Keras glorot_uniform (and zero bias) for the EEGNet block and the dense layer
        for m in (self.eegnet[0], self.eegnet[7], self.eegnet[8], self.classifier):
            nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(self.classifier.bias)
        keras_depthwise_glorot_uniform_(self.eegnet[2].weight, groups=F1)

    def front_end(self, x: torch.Tensor) -> torch.Tensor:
        """self.eegnet(x): the temporal conv ('same' padding, the extra sample on the right for even
        kernels), BatchNorm and depthwise conv composed by temporal_bn_depthwise, then the rest.
        Shape: (batch, F2, 1, n_times // 64)."""
        temporal, bn, depthwise = self.eegnet[0], self.eegnet[1], self.eegnet[2]
        depthwise.constrain_()
        total_pad = temporal.kernel_size[1] - 1
        x = temporal_bn_depthwise(
            x[:, 0], temporal.weight[:, 0, 0, :], depthwise.weight[:, 0, :, 0], bn,
            total_pad // 2, total_pad - total_pad // 2,
        ).unsqueeze(2)
        return self.eegnet[3:](x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Last TCN time step. Shape: (batch, tcn_filters)."""
        x = self.front_end(x)[:, :, 0, :]   # (batch, F2, n_times // 64)
        return self.tcn(x)[:, :, -1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
