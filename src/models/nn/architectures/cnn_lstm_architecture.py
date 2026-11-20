# src/models/nn/architectures/cnn_lstm_architecture.py
import torch
import torch.nn as nn


class CNNLSTMArchitecture(nn.Module):
    """
    CNN + LSTM for EEG classification.
    CNN extracts local patterns, LSTM models temporal dependencies.
    Input: (batch, n_channels, n_times) — via CNN1DAdapter
    Output: (batch, n_classes)
    """

    def __init__(
        self,
        n_channels:   int,
        n_classes:    int,
        n_filters:    int = 64,
        kernel_size:  int = 25,
        n_cnn_layers: int = 2,
        dropout:      float = 0.3,
        pool_size:    int = 4,
        hidden_size:  int = 128,
        n_rnn_layers: int = 2,
        bidirectional: bool = False,
        rnn_type:     str = 'lstm',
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
        self.cnn = nn.Sequential(*cnn_layers)

        # RNN — LSTM or GRU
        rnn_cls = nn.LSTM if rnn_type == 'lstm' else nn.GRU
        self.rnn = rnn_cls(
            input_size=in_ch,
            hidden_size=hidden_size,
            num_layers=n_rnn_layers,
            dropout=dropout if n_rnn_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        rnn_out_size = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Linear(rnn_out_size, n_classes)
        self.dropout = nn.Dropout(dropout)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)                  # (batch, cnn_channels, reduced_time)
        x = x.permute(0, 2, 1)          # (batch, reduced_time, cnn_channels)
        out, _ = self.rnn(x)             # (batch, reduced_time, hidden)
        return self.dropout(out[:, -1])  # last time step

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))