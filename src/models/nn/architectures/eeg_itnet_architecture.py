# src/models/nn/architectures/eeg_itnet_architecture.py
"""
EEG-ITNet (Salami, Andreu-Perez & Gillmeister 2022, "EEG-ITNet: An Explainable Inception Temporal
Convolutional Network for Motor Imagery Classification"), following the authors' reference
implementation (github.com/AbbasSalami/EEG-ITNet, Main.ipynb).

Input layout: (batch, 1, n_channels, n_times)  - via CNN2DAdapter.

    Inception: 3 branches, each
        Conv2d temporal   kernel=(1, k), 'same' padding, no bias, F filters
        BatchNorm2d
        Conv2d depthwise  kernel=(n_channels, 1), groups=F, no bias, per-filter L2 max-norm 1
        BatchNorm2d -> ELU
      with (F, k) = (2, 16), (4, 32), (8, 64); outputs concatenated (14 maps)
    AvgPool(1, 4) -> Dropout
    4 temporal-convolution blocks, dilation 1, 2, 4, 8; each
        2 x [causal depthwise Conv2d kernel=(1, 4) -> BatchNorm2d -> ELU -> Dropout] + input
    Conv2d 1x1, 14 -> 14 maps -> BatchNorm2d -> ELU -> AvgPool(1, 4) -> Dropout
    Flatten -> Linear(n_classes), max-norm 0.25 per class

The paper's kernel lengths and first pooling are in samples at 125 Hz. They are scaled by
sfreq / 125 so that every filter spans the same time and the temporal blocks run at the paper's
31.25 Hz step, as the dilations were chosen to cover the whole trial at that rate. Weight
constraints are applied to the stored weight in place before each forward pass (projection after
every optimizer update, as the reference's Keras constraints do).

Each branch's temporal conv, BatchNorm and depthwise conv are computed together by
temporal_bn_depthwise, without the (batch, F, n_channels, n_times) intermediate whose BatchNorm
dominated the train step; same function, parameters and running statistics as the three layers in
sequence (rounding-level differences in float32).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.nn.blocks.temporal_bn_depthwise import temporal_bn_depthwise

_REF_SFREQ = 125.0


class _MaxNormConv2d(nn.Conv2d):
    """Each output filter is renormalized to an L2 norm of at most max_norm."""

    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def constrain_(self) -> None:
        with torch.no_grad():
            self.weight.copy_(torch.renorm(self.weight, p=2, dim=0, maxnorm=self.max_norm))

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


class _InceptionBranch(nn.Sequential):
    def __init__(self, in_channels: int, n_filters: int, kernel_length: int):
        super().__init__(
            nn.Conv2d(1, n_filters, (1, kernel_length), padding='same', bias=False),
            nn.BatchNorm2d(n_filters),
            _MaxNormConv2d(n_filters, n_filters, (in_channels, 1), groups=n_filters, bias=False,
                           max_norm=1.0),
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # same as nn.Sequential.forward: temporal conv ('same' padding, the extra sample on the
        # right for even kernels), BatchNorm and depthwise conv composed by temporal_bn_depthwise
        temporal, bn, spatial = self[0], self[1], self[2]
        spatial.constrain_()
        total_pad = temporal.kernel_size[1] - 1
        x = temporal_bn_depthwise(
            x[:, 0], temporal.weight[:, 0, 0, :], spatial.weight[:, 0, :, 0], bn,
            total_pad // 2, total_pad - total_pad // 2,
        ).unsqueeze(2)
        return self[4](self[3](x))


class _TCBlock(nn.Module):
    """Two causal depthwise dilated convolutions with a residual connection."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.units = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, (1, kernel_size), dilation=(1, dilation),
                          groups=channels),
                nn.BatchNorm2d(channels),
                nn.ELU(),
                nn.Dropout(dropout),
            )
            for _ in range(2)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for unit in self.units:
            out = unit(F.pad(out, (self.pad, 0)))
        return out + x


class EEGITNetArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes, in_channels, n_times : int
    sfreq : float
        Sampling rate; kernel lengths and the first pooling are scaled by sfreq / 125.
    branch_filters : tuple of int
        Filters of the three inception branches (paper: 2, 4, 8).
    branch_kernels : tuple of int
        Temporal kernel lengths of the three branches at 125 Hz (paper: 16, 32, 64).
    tcn_kernel_size : int
        Kernel of the temporal-convolution blocks (paper: 4).
    n_reduced : int
        Maps of the 1x1 dimension-reduction conv (paper: 14).
    dropout : float
        Dropout everywhere (paper: 0.4 within-subject).
    """

    def __init__(
        self,
        n_classes:       int,
        in_channels:     int,
        n_times:         int,
        sfreq:           float,
        branch_filters:  tuple = (2, 4, 8),
        branch_kernels:  tuple = (16, 32, 64),
        tcn_kernel_size: int   = 4,
        n_reduced:       int   = 14,
        dropout:         float = 0.4,
    ):
        super().__init__()
        scale  = sfreq / _REF_SFREQ
        n_maps = sum(branch_filters)
        self.branches = nn.ModuleList([
            _InceptionBranch(in_channels, f, max(1, round(k * scale)))
            for f, k in zip(branch_filters, branch_kernels)
        ])
        self.pool = nn.Sequential(nn.AvgPool2d((1, max(1, round(4 * scale)))), nn.Dropout(dropout))
        self.tc_blocks = nn.Sequential(*[
            _TCBlock(n_maps, tcn_kernel_size, d, dropout) for d in (1, 2, 4, 8)
        ])
        self.reduction = nn.Sequential(
            nn.Conv2d(n_maps, n_reduced, 1),
            nn.BatchNorm2d(n_reduced),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            feat_dim = self.extract_features(torch.zeros(1, 1, in_channels, n_times)).shape[1]
        self.classifier = _MaxNormLinear(feat_dim, n_classes, max_norm=0.25)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Shape: (batch, n_reduced * reduced_time)."""
        x = torch.cat([branch(x) for branch in self.branches], dim=1)   # (batch, 14, 1, n_times)
        x = self.tc_blocks(self.pool(x))
        return self.reduction(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
