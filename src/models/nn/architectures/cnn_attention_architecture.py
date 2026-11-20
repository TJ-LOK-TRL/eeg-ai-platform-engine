# src/models/nn/architectures/cnn_attention_architecture.py
import torch
import torch.nn as nn


class CNNAttentionArchitecture(nn.Module):
    """
    CNN + Self-Attention for EEG classification.
    CNN extracts local temporal patterns, Attention highlights relevant time steps.
    Input: (batch, n_channels, n_times) — via CNN1DAdapter
    Output: (batch, n_classes)
    """

    def __init__(
        self,
        n_channels:  int,
        n_classes:   int,
        n_filters:   int = 64,
        kernel_size: int = 25,
        n_layers:    int = 3,
        dropout:     float = 0.3,
        pool_size:   int = 4,
        n_heads:     int = 4,
        n_attn_layers: int = 2,
    ):
        super().__init__()

        # CNN backbone — extracts local features
        cnn_layers: list[nn.Module] = []
        in_ch: int = n_channels
        for i in range(n_layers):
            out_ch: int = n_filters * (2 ** i)
            cnn_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.AvgPool1d(pool_size),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)
        self.cnn_out_channels = in_ch

        # Self-Attention — highlights relevant time steps
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.cnn_out_channels,
            nhead=n_heads,
            dropout=dropout,
            batch_first=True,
            dim_feedforward=self.cnn_out_channels * 2,
        )
        self.attention = nn.TransformerEncoder(encoder_layer, num_layers=n_attn_layers)
        self.classifier = nn.LazyLinear(n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)                  # (batch, cnn_channels, reduced_time)
        x = x.permute(0, 2, 1)          # (batch, reduced_time, cnn_channels)
        x = self.attention(x)            # (batch, reduced_time, cnn_channels)
        return x.mean(dim=1)             # global average pooling over time

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))