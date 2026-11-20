# src/models/nn/architectures/sincnet_architecture.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.nn.blocks.sincnet_blocks import SincFilter


class SincNetArchitecture(nn.Module):
    """
    SincNet adapted for EEG (Ravanelli & Bengio 2018).
    Learnable bandpass sinc filters applied per channel (depthwise),
    followed by spatial mixing and classification.

    Input:  (batch, 1, n_channels, n_times) — via CNN2DAdapter
    Output: (batch, n_classes)

    The sinc stage produces a (batch * n_channels, n_filters, n_times) tensor, the largest of the
    network (e.g. 4.8 GB for a 148-trial validation pass at 128 ch x 2001 samples). extract_features
    therefore applies spatial_conv as a kernel-1 conv1d directly on that layout (no permute copy,
    and no slow deterministic cuDNN (n_channels, 1) conv), and rectifies in place when no gradient
    is recorded. Same function and parameters as the original permute + Conv2d formulation (equal
    to ~1e-15 in float64, tests/models/test_sincnet.py).
    """

    def __init__(
        self,
        n_classes:   int,
        n_channels:  int,
        n_times:     int,
        sfreq:       float,
        n_filters:   int   = 32,
        kernel_size: int   = 64,
        f_min:       float = 1.0,
        f_max:       float = 45.0,
        pool_size:   int   = 8,
        dropout:     float = 0.5,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            kernel_size += 1  # enforce odd

        self.sinc_filters = SincFilter(
            n_filters=n_filters,
            kernel_size=kernel_size,
            sfreq=sfreq,
            f_min=f_min,
            f_max=f_max,
        )

        # depthwise spatial conv — mixes channels after sinc filtering
        self.spatial_conv = nn.Conv2d(
            in_channels=n_filters,
            out_channels=n_filters,
            kernel_size=(n_channels, 1),
            bias=False,
        )
        self.bn1     = nn.BatchNorm2d(n_filters)
        self.pool    = nn.AvgPool2d(kernel_size=(1, pool_size))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.LazyLinear(n_classes)

    def _apply_sinc(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply sinc filters independently per channel.
        Input:  (batch, 1, n_channels, n_times)
        Output: (batch, n_filters, n_channels, n_times)
        """
        batch:      int = x.shape[0]
        n_channels: int = x.shape[2]

        # reshape to process each channel independently
        x_reshaped: torch.Tensor = x.squeeze(1).reshape(
            batch * n_channels, 1, x.shape[3]
        )                                                    # (batch*n_ch, 1, n_times)
        filtered:   torch.Tensor = self.sinc_filters(x_reshaped)
                                                             # (batch*n_ch, n_filters, n_times)
        filtered    = filtered.abs()                         # rectification
        return filtered.reshape(
            batch, n_channels, self.sinc_filters.n_filters, -1
        ).permute(0, 2, 1, 3)                               # (batch, n_filters, n_channels, n_times)

    def _sinc_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """
        spatial_conv(_apply_sinc(x)) without materializing the permuted
        (batch, n_filters, n_channels, n_times) copy.
        Input:  (batch, 1, n_channels, n_times)
        Output: (batch, n_filters, 1, n_times)
        """
        batch, n_channels, n_times = x.shape[0], x.shape[2], x.shape[3]
        filtered: torch.Tensor = self.sinc_filters(x.reshape(batch * n_channels, 1, n_times))
        # in-place rectification only when autograd does not need the pre-abs values
        filtered = filtered.abs_() if not torch.is_grad_enabled() else filtered.abs()
        n_filters: int = filtered.shape[1]
        weight: torch.Tensor = self.spatial_conv.weight[:, :, :, 0]        # (out, n_filters, n_ch)
        weight = weight.permute(0, 2, 1).reshape(weight.shape[0], n_channels * n_filters, 1)
        return F.conv1d(filtered.reshape(batch, n_channels * n_filters, -1), weight).unsqueeze(2)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Intermediate features before classification head.
        Shape: (batch, n_filters * reduced_time)
        """
        x: torch.Tensor = self._sinc_spatial(x)             # (batch, n_filters, 1, n_times)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass.
        Shape: (batch, n_classes)
        """
        return self.classifier(self.extract_features(x))