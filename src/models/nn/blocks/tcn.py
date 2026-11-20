# src/models/nn/blocks/tcn.py
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class _CausalConv1d(nn.Module):
    """Causal Conv1d with left-only padding."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv    = weight_norm(nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=self.padding))
        self.dropout = nn.Dropout(dropout)
        self.relu    = nn.ReLU()
        nn.init.normal_(self.conv.weight, 0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x[:, :, :-self.padding] if self.padding else x  # remove future context
        return self.dropout(self.relu(x))


class _TCNResidualBlock(nn.Module):
    """Two causal dilated conv layers with residual connection."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1    = _CausalConv1d(in_ch,  out_ch, kernel_size, dilation, dropout)
        self.conv2    = _CausalConv1d(out_ch, out_ch, kernel_size, dilation, dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        nn.init.normal_(self.downsample.weight, 0, 0.01) if self.downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out      = self.conv2(self.conv1(x))
        residual = self.downsample(x) if self.downsample else x
        return torch.relu(out + residual)


class TCNBlock(nn.Module):
    """
    Temporal Convolutional Network.
    Input:  (batch, seq_len, embed_dim)  — same as TransformerBlock
    Output: (batch, seq_len, embed_dim)
    """

    def __init__(
        self,
        embed_dim:   int,
        num_levels:  int   = 4,
        kernel_size: int   = 8,
        dropout:     float = 0.1,
    ) -> None:
        super().__init__()
        layers = []
        for i in range(num_levels):
            dilation = 2 ** i
            layers.append(_TCNResidualBlock(
                in_ch=embed_dim if i == 0 else embed_dim,
                out_ch=embed_dim,
                kernel_size=kernel_size,
                dilation=dilation,
                dropout=dropout,
            ))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TCN expects (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        x = self.network(x)
        return x.permute(0, 2, 1)