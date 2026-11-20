# src/models/nn/architectures/ifnet_architecture.py
"""
IFNet (Wang, Yao & Wang 2023, "IFNet: An Interactive Frequency Convolutional Neural Network for
Enhancing Motor Imagery Decoding From EEG"), following the authors' implementation
(github.com/Jiaheng-Wang/IFNet, TEEGM/models/IFNet.py and config.py).

Input layout: (batch, n_bands * n_channels, n_times)  - via CNN1DAdapter: the trials already
band-passed, the bands stacked along the channels, band-major. The reference filters each whole
trial before the network (TEEGM/data/datasets.py: 5th-order Butterworth, 4-16 and 16-40 Hz, scipy
lfilter from the start of the trial), then crops it.

    Conv1d 1x1, groups=n_bands (one group per band), n_bands * n_channels -> n_bands * F, no bias
      -> BatchNorm1d
    per band b: depthwise Conv1d F -> F, kernel k_b, zero padding k_b // 2, no bias -> BatchNorm1d
      with k_0 = 63 and k_1 = k_0 // 2 at 250 Hz
    sum over bands -> GELU -> AvgPool1d(125) -> Dropout(0.5)
    Flatten -> Linear(n_classes)

The temporal kernel and pooling are in samples at 250 Hz and are scaled by sfreq / 250. Weights
are initialized as in the reference (truncated normal, std 0.01, for convs and the linear layer).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

_REF_SFREQ = 250.0


class IFNetArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes, n_times : int
    in_channels : int
        Channels of each band (the electrodes); the input has n_bands * in_channels.
    sfreq : float
    n_bands : int
        Bands stacked in the input (reference: 2, its RADIX).
    n_features : int
        Feature maps per band (F; reference: 64).
    kernel_size : int
        Temporal kernel of the first band at 250 Hz (reference: 63); each next band halves it
        (kept odd: 63, 31 at 250 Hz as in the reference).
    patch_size : int
        Temporal average pooling at 250 Hz (reference: 125, 0.5 s).
    dropout : float
    """

    def __init__(
        self,
        n_classes:    int,
        in_channels:  int,
        n_times:      int,
        sfreq:        float,
        n_bands:      int   = 2,
        n_features:   int   = 64,
        kernel_size:  int   = 63,
        patch_size:   int   = 125,
        dropout:      float = 0.5,
    ):
        super().__init__()
        radix = n_bands
        scale = sfreq / _REF_SFREQ
        kernel = max(1, round(kernel_size * scale)) | 1          # odd, so 'same' length
        patch = min(n_times, max(1, round(patch_size * scale)))
        self.n_features = n_features

        self.spatial = nn.Conv1d(radix * in_channels, radix * n_features, 1, groups=radix, bias=False)
        self.spatial_bn = nn.BatchNorm1d(radix * n_features)
        self.temporal = nn.ModuleList()
        self.temporal_bn = nn.ModuleList()
        for _ in range(radix):
            self.temporal.append(nn.Conv1d(n_features, n_features, kernel, padding=kernel // 2,
                                           groups=n_features, bias=False))
            self.temporal_bn.append(nn.BatchNorm1d(n_features))
            kernel = max(1, kernel // 2) | 1
        self.pool = nn.AvgPool1d(patch, patch)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(n_features * (n_times // patch), n_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Shape: (batch, n_features * (n_times // patch))."""
        out = self.spatial_bn(self.spatial(x))
        out = torch.split(out, self.n_features, dim=1)
        out = sum(bn(conv(o)) for o, conv, bn in zip(out, self.temporal, self.temporal_bn))
        out = self.dropout(self.pool(F.gelu(out)))
        return out.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
