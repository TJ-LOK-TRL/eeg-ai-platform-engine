import torch
import torch.nn as nn
from src.models.nn.blocks.rnn_blocks import RNNBlock


class LSTMArchitecture(nn.Module):
    """
    LSTM architecture for EEG classification.
    Input: (batch, times, channels) — via LSTMAdapter
    """

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.backbone = RNNBlock(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            rnn_type='lstm',
        )
        self.classifier = nn.Linear(self.backbone.output_size, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Intermediate features from the LSTM backbone.
        Shape: (batch, hidden_size * num_directions)
        """
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass — LSTM backbone + classifier head.
        Shape: (batch, n_classes)
        """
        return self.classifier(self.extract_features(x))