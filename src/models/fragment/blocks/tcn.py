# src/models/fragment/blocks/tcn.py
from __future__ import annotations

from torch import nn

from src.models.fragment.core import AutoBlockBase, InShape
from src.models.nn.blocks.tcn import TCNBlock as _TCNBlock
from src.models.nn.blocks.tcn_blocks import Chomp1d as _Chomp1d


class AutoChomp1d(AutoBlockBase):
    """Remove chomp_size elements from the end of the time dimension."""

    def __init__(self, chomp_size: int) -> None:
        self.chomp_size = chomp_size

    def out_shape(self, in_shape: InShape) -> InShape:
        return (*in_shape[:-1], in_shape[-1] - self.chomp_size)

    def build(self, _in_shape: InShape) -> nn.Module:
        return _Chomp1d(self.chomp_size)


class AutoTCNBlock(AutoBlockBase):
    """Temporal Convolutional Network block. Preserves in_shape."""

    def __init__(
        self,
        num_levels:  int   = 4,
        kernel_size: int   = 8,
        dropout:     float = 0.1,
    ) -> None:
        self.num_levels  = num_levels
        self.kernel_size = kernel_size
        self.dropout     = dropout

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape     # TCN is shape-preserving

    def build(self, in_shape: InShape) -> nn.Module:
        return _TCNBlock(
            embed_dim=   in_shape[-1],
            num_levels=  self.num_levels,
            kernel_size= self.kernel_size,
            dropout=     self.dropout,
        )
