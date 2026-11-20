# src/models/fragment/blocks/transformers.py
from __future__ import annotations

import torch.nn as nn

from src.models.fragment.core import AutoBlockBase, InShape
from src.models.nn.blocks.transformers.transformer import TransformerBlock as _TransformerBlock
from src.models.nn.blocks.transformers.performer import PerformerBlock as _PerformerBlock
from src.models.nn.blocks.transformers.llama_transformer import LlamaTransformerBlock as _LlamaTransformerBlock
from src.models.nn.blocks.transformers.conformer import ConformerBlock as _ConformerBlock


class AutoTransformerBlock(AutoBlockBase):
    """Multi-head self-attention + FFN block. Preserves in_shape."""

    def __init__(
        self,
        num_heads:             int   = 2,
        num_layers:            int   = 2,
        dropout:               float = 0.3,
        dim_feedforward_scale: int   = 2,
        positional_encoding:   bool  = True,
        max_len:               int   = 500,
    ):
        self.num_heads             = num_heads
        self.num_layers            = num_layers
        self.dropout               = dropout
        self.dim_feedforward_scale = dim_feedforward_scale
        self.positional_encoding   = positional_encoding
        self.max_len               = max_len

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape     # transformer preserves shape

    def build(self, in_shape: InShape) -> nn.Module:
        return _TransformerBlock(
            embed_dim=             in_shape[-1],
            num_heads=             self.num_heads,
            num_layers=            self.num_layers,
            dropout=               self.dropout,
            dim_feedforward_scale= self.dim_feedforward_scale,
            positional_encoding=   self.positional_encoding,
            max_len=               self.max_len,
        )


class AutoPerformerBlock(AutoBlockBase):
    """FAVOR+ linear-attention block. Preserves in_shape."""

    def __init__(
        self,
        num_heads:    int   = 4,
        num_features: int   = 64,
        num_layers:   int   = 2,
        dropout:      float = 0.1,
    ):
        self.num_heads    = num_heads
        self.num_features = num_features
        self.num_layers   = num_layers
        self.dropout      = dropout

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        return _PerformerBlock(
            embed_dim=    in_shape[-1],
            num_heads=    self.num_heads,
            num_features= self.num_features,
            num_layers=   self.num_layers,
            dropout=      self.dropout,
        )


class AutoLlamaTransformerBlock(AutoBlockBase):
    """RoPE-based transformer block (LLaMA-style). Preserves in_shape."""

    def __init__(self, num_heads: int = 2, num_layers: int = 2):
        self.num_heads  = num_heads
        self.num_layers = num_layers

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        return _LlamaTransformerBlock(
            embed_dim=  in_shape[-1],
            num_heads=  self.num_heads,
            num_layers= self.num_layers,
        )


class AutoConformerBlock(AutoBlockBase):
    """Conformer (conv + attention) block. Preserves in_shape."""

    def __init__(
        self,
        num_heads:                  int   = 4,
        ffn_dim:                    int   = 128,
        num_layers:                 int   = 2,
        depthwise_conv_kernel_size: int   = 31,
        dropout:                    float = 0.1,
    ):
        self.num_heads                  = num_heads
        self.ffn_dim                    = ffn_dim
        self.num_layers                 = num_layers
        self.depthwise_conv_kernel_size = depthwise_conv_kernel_size
        self.dropout                    = dropout

    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        return _ConformerBlock(
            embed_dim=                  in_shape[-1],
            num_heads=                  self.num_heads,
            ffn_dim=                    self.ffn_dim,
            num_layers=                 self.num_layers,
            depthwise_conv_kernel_size= self.depthwise_conv_kernel_size,
            dropout=                    self.dropout,
        )
