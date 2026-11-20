import torch
import torch.nn as nn

class CNN1DArchitecture(nn.Module):
    """
    1D CNN architecture for EEG classification.
    Input: (batch, channels, times) — via CNN1DAdapter
    """

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        n_filters: int = 64,
        kernel_size: int = 25,
        n_layers: int = 3,
        dropout: float = 0.3,
        pool_size: int = 4,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch: int = n_channels
        for i in range(n_layers):
            out_ch: int = n_filters * (2 ** i)
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.AvgPool1d(pool_size),
            ]
            in_ch = out_ch
        self.backbone   = nn.Sequential(*layers)
        self.classifier = nn.LazyLinear(n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Intermediate features before the classification head.
        Shape: (batch, n_filters * n_layers * reduced_time)
        """
        return self.backbone(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass — backbone + classifier head.
        Shape: (batch, n_classes)
        """
        return self.classifier(self.extract_features(x))