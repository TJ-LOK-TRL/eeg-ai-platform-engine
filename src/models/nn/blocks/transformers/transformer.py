# src/models/nn/blocks/transformers/transformer.py
import math
import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """
    Standard PyTorch TransformerEncoder with optional sinusoidal positional encoding.

    Input:  (batch, seq_len, embed_dim)
    Output: (batch, seq_len, embed_dim)
    """

    def __init__(
        self,
        embed_dim:             int,
        num_heads:             int   = 2,
        num_layers:            int   = 2,
        dropout:               float = 0.3,
        dim_feedforward_scale: int   = 2,
        positional_encoding:   bool  = True,
        max_len:               int   = 500,
    ):
        super().__init__()
        self._positional_encoding = positional_encoding
        self._pos_dropout         = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * dim_feedforward_scale,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        if positional_encoding:
            pe  = torch.zeros(max_len, embed_dim)
            pos = torch.arange(0, max_len).unsqueeze(1).float()
            div = torch.exp(
                torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
            )
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer('pos_enc', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._positional_encoding:
            x = self._pos_dropout(x + self.pos_enc[:, :x.size(1)])
        return self.encoder(x)