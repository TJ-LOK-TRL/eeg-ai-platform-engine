# src/models/nn/blocks/rnn_blocks.py
import torch
import torch.nn as nn
from typing import Literal


class RNNBlock(nn.Module):
    """
    Shared block for LSTM and GRU.
    Input: (batch, times, channels)
    Output: (batch, hidden_size)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
        rnn_type: Literal['lstm', 'gru'] = 'lstm',
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional

        if rnn_type == 'lstm':
            rnn_cls = nn.LSTM
        elif rnn_type == 'gru':
            rnn_cls = nn.GRU
        else:
            raise ValueError(f'Unsupported rnn_type: {rnn_type}')
        
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, times, channels)
        _, h_n = self.rnn(x)
        if isinstance(h_n, tuple):  # LSTM returns (h_n, c_n)
            h_n = h_n[0]
        # Final state of each direction of the last layer. The backward direction ends at the
        # first timestep: at the last timestep it has seen only that one sample.
        out = torch.cat([h_n[-2], h_n[-1]], dim=1) if self.bidirectional else h_n[-1]
        return self.dropout(out)

    @property
    def output_size(self) -> int:
        return self.hidden_size * (2 if self.bidirectional else 1)