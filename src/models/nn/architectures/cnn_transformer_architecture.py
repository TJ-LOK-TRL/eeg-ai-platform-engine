# src/models/nn/architectures/cnn_transformer_architecture.py
import torch
import torch.nn as nn
import math


class CNNTransformerArchitecture(nn.Module):
    """
    CNN + Transformer for EEG classification.
    CNN reduces and structures the signal, Transformer captures long-range dependencies.
    Input: (batch, n_channels, n_times) — via CNN1DAdapter
    Output: (batch, n_classes)
    """

    def __init__(
        self,
        n_channels:    int,
        n_classes:     int,
        n_filters:     int = 64,
        kernel_size:   int = 25,
        n_cnn_layers:  int = 2,
        dropout:       float = 0.3,
        pool_size:     int = 4,
        n_heads:       int = 4,
        n_tf_layers:   int = 2,
        d_ff:          int = 256,
    ):
        super().__init__()

        # CNN backbone
        cnn_layers: list[nn.Module] = []
        in_ch: int = n_channels
        for i in range(n_cnn_layers):
            out_ch: int = n_filters * (2 ** i)
            cnn_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.AvgPool1d(pool_size),
            ]
            in_ch = out_ch
        self.cnn     = nn.Sequential(*cnn_layers)
        self.d_model = in_ch

        # positional encoding
        self.pos_dropout = nn.Dropout(dropout)
        self._register_pos_encoding(max_len=500)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_tf_layers)
        self.classifier  = nn.LazyLinear(n_classes)

    def _register_pos_encoding(self, max_len: int) -> None:
        pe  = torch.zeros(max_len, self.d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pos_enc', pe.unsqueeze(0))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x   = self.cnn(x)                                        # (batch, d_model, T)
        x   = x.permute(0, 2, 1)                                 # (batch, T, d_model)
        x   = self.pos_dropout(x + self.pos_enc[:, :x.size(1)]) # add positional encoding
        x   = self.transformer(x)                                 # (batch, T, d_model)
        return x.mean(dim=1)                                      # global avg pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))