# src/models/nn/architectures/eeg_encoder_architecture.py
from typing import List, Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.nn.blocks.dilated_conv import PhaseDilatedConv1dL2
from src.models.nn.blocks.l2_layers import Conv1dL2, Conv2dL2, LinearL2
from src.models.nn.blocks.temporal_bn_depthwise import temporal_bn_depthwise
from src.models.nn.blocks.tcn_blocks import Chomp1d
from src.models.nn.blocks.transformers import LlamaTransformerBlock

# Blocks

class EEGEncoderTCNBlock(nn.Module):
    """
    Temporal Convolutional Network block with dilated causal convolutions.
    Input:  (batch, seq_len, input_dim)
    Output: (batch, seq_len, filters)
    """

    def __init__(
        self,
        input_dim:    int,
        depth:        int,
        kernel_size:  int,
        filters:      int,
        dropout:      float,
        weight_decay: float = 0.0,
        max_norm:     float = 0.6,
    ):
        super().__init__()
        # ReLU, not the SiLU of cn1/cn2: the reference passes its activation argument by position
        # into weight_decay, so its residual activation stays the 'relu' default.
        self.activation = F.relu
        self.downsample = nn.Conv1d(input_dim, filters, 1) if input_dim != filters else None
        # cn1 and cn2 are unpadded: shorter sequences are left-padded with zeros up to this length
        self.min_len    = 2 * (kernel_size - 1) + 1

        self.cn1 = nn.Sequential(
            Conv1dL2(input_dim, filters, kernel_size, weight_decay=weight_decay),
            nn.BatchNorm1d(filters),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.cn2 = nn.Sequential(
            Conv1dL2(filters, filters, kernel_size, weight_decay=weight_decay),
            nn.BatchNorm1d(filters),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.ModuleList()
        for i in range(depth - 1):
            dilation = 2 ** (i + 1)
            padding  = (kernel_size - 1) * dilation
            # PhaseDilatedConv1dL2: same layer as Conv1dL2, computed without PyTorch's slow
            # dilated-conv path (see src/models/nn/blocks/dilated_conv.py).
            self.blocks.append(nn.Sequential(
                PhaseDilatedConv1dL2(filters if i > 0 else input_dim, filters, kernel_size,
                                     padding=padding, dilation=dilation, weight_decay=weight_decay),
                Chomp1d(padding),
                nn.BatchNorm1d(filters),
                nn.ReLU(),
                nn.Dropout(dropout),
                PhaseDilatedConv1dL2(filters, filters, kernel_size,
                                     padding=padding, dilation=dilation, weight_decay=weight_decay),
                Chomp1d(padding),
                nn.BatchNorm1d(filters),
                nn.ReLU(),
                nn.Dropout(dropout),
            ))

        self._init_weights(max_norm)

    def _init_weights(self, max_norm: float) -> None:
        for block in self.blocks:
            for layer in block:
                if isinstance(layer, nn.Conv1d):
                    nn.init.kaiming_uniform_(layer.weight)
                    nn.utils.clip_grad_norm_(layer.parameters(), max_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.transpose(1, 2)
        if out.shape[2] < self.min_len:
            out = F.pad(out, (self.min_len - out.shape[2], 0))
        out = self.cn2(self.cn1(out))
        res = self.downsample(out) if self.downsample is not None else out

        for i, block in enumerate(self.blocks):
            out = block(out) + (res if i == 0 else self.blocks[i - 1](res))
            out = self.activation(out)

        return out.transpose(1, 2)
    
class EEGEncoderConvBlock(nn.Module):
    """
    EEGNet-style convolutional block adapted for the EEGEncoder.

    Input:  (batch, 1, n_channels, n_times)
    Output: (batch, F2, reduced_time, 1)

    Parameters
    ----------
    F1 : int
        Number of temporal filters.
    D : int
        Depth multiplier for the depthwise conv.
    F2 : int | None
        Number of pointwise filters. None → F1 * D.
    kern_length : int
        Temporal convolution kernel length.
    pool_size : int
        Second average pooling kernel size.
    in_chans : int
        Number of EEG channels.
    dropout : float
        Dropout probability.
    weight_decay : float
        Per-layer L2 coefficient (0.0 = disabled).
    """

    def __init__(
        self,
        F1:           int   = 8,
        kern_length:  int   = 64,
        pool_size:    int   = 7,
        D:            int   = 2,
        F2:           Optional[int] = None,
        in_chans:     int   = 22,
        dropout:      float = 0.5,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        _F2 = F2 if F2 is not None else F1 * D

        self.conv1      = Conv2dL2(1, F1, (kern_length, 1), padding='same', weight_decay=weight_decay)
        self.bn1        = nn.BatchNorm2d(F1)
        self.depthwise  = Conv2dL2(F1, _F2, (1, in_chans), groups=F1, weight_decay=weight_decay)
        self.bn2        = nn.BatchNorm2d(_F2)
        self.activation = nn.ELU()
        self.avgpool1   = nn.AvgPool2d((8, 1))
        self.dropout1   = nn.Dropout(dropout)
        self.conv2      = Conv2dL2(_F2, _F2, (16, 1), padding='same', weight_decay=weight_decay)
        self.bn3        = nn.BatchNorm2d(_F2)
        self.avgpool2   = nn.AvgPool2d((pool_size, 1))
        self.dropout2   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # conv1 + bn1 + depthwise computed without the (batch, F1, n_times, n_channels)
        # intermediate (see temporal_bn_depthwise); same function and parameters as
        # self.depthwise(self.bn1(self.conv1(x.permute(0, 1, 3, 2)))). padding='same' with the
        # even kernel pads (K - 1) // 2 before and the rest after, as nn.Conv2d does.
        k = self.conv1.conv.weight.shape[2]
        x = temporal_bn_depthwise(
            x[:, 0], self.conv1.conv.weight[:, 0, :, 0], self.depthwise.conv.weight[:, 0, 0, :], self.bn1,
            (k - 1) // 2, k - 1 - (k - 1) // 2,
        ).unsqueeze(3)                      # (batch, F2, n_times, 1)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.dropout1(self.avgpool1(x))
        x = self.bn3(self.conv2(x))
        x = self.activation(x)
        x = self.dropout2(self.avgpool2(x))
        return x

ConvBlock = EEGEncoderConvBlock
TCNBlock = EEGEncoderTCNBlock

# Main Arch

class EEGEncoderArchitecture(nn.Module):
    """
    EEGEncoder: EEGNet ConvBlock + N parallel DSTS blocks.
    Each DSTS block = dropout + TCN + Stable Transformer (LLaMA).
    Input: (batch, 1, n_channels, n_times)
    """

    def __init__(
        self,
        n_classes:      int = 4,
        in_channels:    int = 22,
        n_windows:      int = 5,
        eegn_F1:        int = 16,
        eegn_D:         int = 2,
        eegn_kern_size: int = 64,
        eegn_pool_size: int = 7,
        eegn_dropout:   float = 0.3,
        eegn_weight_decay: float = 0.009,
        tcn_depth:      int = 2,
        tcn_kernel_size: int = 4,
        tcn_filters:    int = 32,
        tcn_dropout:    float = 0.3,
        tcn_weight_decay: float = 0.009,
        fuse: Literal['average', 'concat'] = 'average',
    ):
        super().__init__()
        self.n_windows = n_windows
        self.fuse      = fuse
        F2 = eegn_F1 * eegn_D

        self.conv_block = ConvBlock(
            F1=eegn_F1,
            kern_length=eegn_kern_size,
            pool_size=eegn_pool_size,
            D=eegn_D,
            in_chans=in_channels,
            dropout=eegn_dropout,
            weight_decay=eegn_weight_decay,
        )
        self.aa_drop    = nn.Dropout(0.3)
        self.tcn_blocks = nn.ModuleList([
            TCNBlock(F2, tcn_depth, tcn_kernel_size, tcn_filters, tcn_dropout, tcn_weight_decay)
            for _ in range(n_windows)
        ])
        self.trm_blocks = nn.ModuleList([
            LlamaTransformerBlock(embed_dim=F2, num_heads=2)
            for _ in range(n_windows)
        ])
        self.dense_layers = nn.ModuleList([
            LinearL2(tcn_filters, n_classes, weight_decay=0.5)
            for _ in range(n_windows)
        ])
        if fuse == 'concat':
            self.final_dense = LinearL2(n_classes * n_windows, n_classes, weight_decay=0.5)

    def _encode_windows(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Shared backbone: ConvBlock + TCN + Transformer per window.
        Returns a list of (batch, tcn_filters) tensors, one per window.
        """
        x = self.conv_block(x)
        x = x[:, :, :, 0].permute(0, 2, 1)  # (batch, seq_len, F2)

        window_feats: List[torch.Tensor] = []
        for i in range(self.n_windows):
            window:  torch.Tensor = self.aa_drop(x)
            tcn_out: torch.Tensor = self.tcn_blocks[i](window)[:, -1, :]
            trm_out: torch.Tensor = self.trm_blocks[i](window).mean(dim=1)
            fused:   torch.Tensor = tcn_out + F.dropout(trm_out, p=0.3, training=self.training)
            window_feats.append(fused)

        return window_feats

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Intermediate features for fusion — no classification heads.
        Shape: (batch, tcn_filters * n_windows)
        """
        return torch.cat(self._encode_windows(x), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass — backbone + dense heads + fusion strategy.
        Shape: (batch, n_classes)
        """
        window_feats: List[torch.Tensor] = self._encode_windows(x)
        sw_outputs:   List[torch.Tensor] = [
            self.dense_layers[i](f) for i, f in enumerate(window_feats)
        ]

        if self.fuse == 'average':
            return torch.mean(torch.stack(sw_outputs, dim=0), dim=0)
        else:
            return self.final_dense(torch.cat(sw_outputs, dim=1))