# src/models/nn/blocks/conv_block.py
import torch
import torch.nn as nn
from src.models.nn.blocks.l2_layers import Conv1dL2


class ConvBlock(nn.Module):
    """
    Simple stacked Conv1d with BN + ELU + AvgPool.
    Input:  (batch, in_channels, n_times)
    Output: (batch, reduced_seq, filters)
    """

    def __init__(
        self,
        in_channels:  int,
        filters:      int   = 32,
        kernel_size:  int   = 25,
        n_layers:     int   = 2,
        dropout:      float = 0.3,
        pool_size:    int   = 4,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        layers = []
        in_ch  = in_channels
        for _ in range(n_layers):
            layers += [
                Conv1dL2(in_ch, filters, kernel_size,
                         padding=kernel_size // 2, weight_decay=weight_decay),
                nn.BatchNorm1d(filters),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.AvgPool1d(pool_size),
            ]
            in_ch = filters
        self.conv    = nn.Sequential(*layers)
        self._filters = filters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)           # (batch, filters, reduced_time)
        return out.permute(0, 2, 1)  # (batch, reduced_time, filters)