# src/models/nn/blocks/transformers/conformer.py
import torch
import torch.nn as nn
from torchaudio.models import Conformer


class ConformerBlock(nn.Module):
    """
    Conformer: Convolution-augmented Transformer.
    Input:  (batch, seq_len, embed_dim)
    Output: (batch, seq_len, embed_dim)
    """

    def __init__(
        self,
        embed_dim:                  int,
        num_heads:                  int   = 4,
        ffn_dim:                    int   = 128,
        num_layers:                 int   = 2,
        depthwise_conv_kernel_size: int   = 31,
        dropout:                    float = 0.1,
    ) -> None:
        super().__init__()
        self.conformer = Conformer(
            input_dim=embed_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = torch.full((x.size(0),), x.size(1), dtype=torch.int32, device=x.device)
        out, _  = self.conformer(x, lengths)
        return out