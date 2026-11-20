import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShallowConvNetArchitecture(nn.Module):
    """
    ShallowConvNet architecture (Schirrmeister et al. 2017).
    Temporal conv -> Spatial conv -> Squaring -> Mean pooling -> Log -> FC

    The temporal and spatial convs have no bias and nothing between them, so extract_features
    applies them as ONE conv with kernel (n_channels, temporal_kernel_size) whose weight is their
    composition (see _spatio_temporal_conv), as DeepConvNetArchitecture does. Same function and
    parameters (state_dict keys unchanged), no (batch, n_temporal_filters, n_channels, time)
    intermediate, which dominated the train step with many channels (Schirrmeister2017, 128 ch:
    ~45 s per epoch).
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        n_temporal_filters: int = 40,
        temporal_kernel_size: int = 25,
        pool_kernel_size: int = 75,
        pool_stride: int = 15,
        dropout: float = 0.5,
    ):
        super().__init__()

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=n_temporal_filters,
            kernel_size=(1, temporal_kernel_size),
            bias=False,
        )
        self.spatial_conv = nn.Conv2d(
            in_channels=n_temporal_filters,
            out_channels=n_temporal_filters,
            kernel_size=(n_channels, 1),
            bias=False,
        )
        self.batch_norm = nn.BatchNorm2d(n_temporal_filters)
        self.pool       = nn.AvgPool2d(
            kernel_size=(1, pool_kernel_size),
            stride=(1, pool_stride),
        )
        self.dropout = nn.Dropout(dropout)

        dummy: torch.Tensor = torch.zeros(1, 1, n_channels, n_times)
        dummy = self.temporal_conv(dummy)
        dummy = self.spatial_conv(dummy)
        dummy = self.pool(dummy)
        flatten_size: int = dummy.view(1, -1).shape[1]

        self.classifier = nn.Linear(flatten_size, n_classes)
        self._init_weights(n_temporal_filters, n_classes, flatten_size // n_temporal_filters)

    def _init_weights(self, n_filters: int, n_classes: int, n_pooled: int) -> None:
        """
        As the authors' braindecode implementation: Xavier uniform weights, zero bias. There the
        classifier is a conv whose kernel spans the n_pooled time steps, so its fans are
        n_filters * n_pooled and n_classes * n_pooled.
        """
        nn.init.xavier_uniform_(self.temporal_conv.weight)
        nn.init.xavier_uniform_(self.spatial_conv.weight)
        bound = math.sqrt(6.0 / ((n_filters + n_classes) * n_pooled))
        nn.init.uniform_(self.classifier.weight, -bound, bound)
        nn.init.zeros_(self.classifier.bias)

    def _spatio_temporal_conv(self, x: torch.Tensor) -> torch.Tensor:
        """self.spatial_conv(self.temporal_conv(x)) computed as a single conv1d over the EEG channels."""
        weight = torch.einsum('oic,ik->ock', self.spatial_conv.weight[:, :, :, 0], self.temporal_conv.weight[:, 0, 0, :])
        return F.conv1d(x[:, 0], weight).unsqueeze(2)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Intermediate features before the classification head.
        Shape: (batch, n_temporal_filters * reduced_time)
        """
        x = self._spatio_temporal_conv(x)
        x = self.batch_norm(x)
        x = x ** 2
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.dropout(x)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass — backbone + classifier head.
        Shape: (batch, n_classes)
        """
        return self.classifier(self.extract_features(x))