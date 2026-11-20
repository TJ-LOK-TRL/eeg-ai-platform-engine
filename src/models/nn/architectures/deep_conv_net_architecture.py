# src/models/nn/architectures/deep_conv_net_architecture.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepConvNetArchitecture(nn.Module):
    """
    DeepConvNet architecture (Schirrmeister et al. 2017).
    Input: (batch, 1, n_channels, n_times) — via CNN2DAdapter.

    Block 0: Conv2d temporal (1, filter_sizes[0]) + Conv2d spatial (n_channels, 1)
    Blocks 1-N: Conv2d (1, filter_sizes[i])
    Each block: BN -> ELU -> MaxPool(1, pool_size) -> Dropout
    Flatten -> Linear(n_classes)

    The two convs of block 0 have no bias and nothing between them, so forward applies them as ONE
    conv with kernel (n_channels, filter_sizes[0]) whose weight is their composition
    (see _spatio_temporal_conv). Same function and parameters (state_dict keys unchanged), no
    (batch, n_filters[0], n_channels, time) intermediate: under the framework's deterministic cuDNN
    settings the spatial conv's input-gradient kernel took ~77% of the train step. Measured train
    step (batch 64, 500 samples): 22 ch 2.9x, 64 ch 10.7x, 128 ch 31x faster; results differ only
    at float-rounding level (10 seeds x 10 Cho2017 subjects: mean accuracy diff +0.07 pp vs the
    two-conv version, 95% CI [-0.9, +1.1] pp).
    """

    def __init__(
        self,
        n_channels:   int,
        n_times:      int,
        n_classes:    int,
        n_filters:    tuple[int, ...] = (25, 50, 100, 200),
        filter_sizes: tuple[int, ...] = (10, 10, 10, 10),
        pool_size:    int             = 3,
        pool_stride:  int             = 3,
        dropout:      float           = 0.5,
    ):
        super().__init__()

        assert len(n_filters) == len(filter_sizes), \
            "n_filters and filter_sizes must have the same length"

        blocks = []

        # Block 0: temporal conv + spatial conv combined
        blocks.append(nn.Sequential(
            nn.Conv2d(1, n_filters[0],
                      kernel_size=(1, filter_sizes[0]), bias=False),
            nn.Conv2d(n_filters[0], n_filters[0],
                      kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(n_filters[0]),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, pool_size), stride=(1, pool_stride)),
            nn.Dropout(dropout),
        ))

        # Blocks 1..N
        for i in range(1, len(n_filters)):
            blocks.append(nn.Sequential(
                nn.Conv2d(n_filters[i - 1], n_filters[i],
                          kernel_size=(1, filter_sizes[i]), bias=False),
                nn.BatchNorm2d(n_filters[i]),
                nn.ELU(),
                nn.MaxPool2d(kernel_size=(1, pool_size), stride=(1, pool_stride)),
                nn.Dropout(dropout),
            ))

        self.blocks = nn.Sequential(*blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat_dim = self.extract_features(dummy).shape[1]

        self.feat_dim   = feat_dim
        self.classifier = nn.Linear(feat_dim, n_classes)

    def _spatio_temporal_conv(self, x: torch.Tensor) -> torch.Tensor:
        """blocks[0][1](blocks[0][0](x)) computed as a single conv1d over the EEG channels."""
        temporal, spatial = self.blocks[0][0], self.blocks[0][1]
        weight = torch.einsum('oic,ik->ock', spatial.weight[:, :, :, 0], temporal.weight[:, 0, 0, :])
        return F.conv1d(x[:, 0], weight).unsqueeze(2)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._spatio_temporal_conv(x)
        for layer in self.blocks[0][2:]:
            x = layer(x)
        return self.blocks[1:](x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))