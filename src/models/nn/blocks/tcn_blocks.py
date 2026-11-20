# src/models/nn/blocks/tcn_blocks.py
import torch
import torch.nn as nn

class Chomp1d(nn.Module):
    """Remove extra padding added for causal convolutions."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()