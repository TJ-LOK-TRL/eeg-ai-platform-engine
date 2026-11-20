# src/models/nn/architectures/eeg_simpleconv_architecture.py
"""
EEG-SimpleConv (El Ouahidi, Gripon, Pasdeloup, Bouallegue, Farrugia & Lioi 2024, "A Strong and
Simple Deep Learning Baseline for BCI Motor Imagery Decoding"), following the authors'
implementation (github.com/elouayas/EEGSimpleConv, models/EEGSimpleConv.py).

Input layout: (batch, n_channels, n_times)  - via CNN1DAdapter.

    Resample to resample_freq (torchaudio sinc interpolation)
    Conv1d n_channels -> W, kernel S, zero padding S // 2, no bias -> BatchNorm1d -> ReLU
    K blocks, each
        Conv1d -> BatchNorm1d -> MaxPool1d(2) -> ReLU -> Conv1d -> BatchNorm1d -> ReLU
      (no bias; the width grows by int(1.414 * width) from the second block on)
    Mean over time -> Linear(n_classes)

Defaults are the authors' within-subject configuration for BCI IV 2a (run_results.ipynb:
W=85, K=1, 95 Hz, S=15). The paper's training ingredients (Euclidean alignment, Mixup, test-time
BatchNorm statistics) belong to the training pipeline, not to the network, and are not part of it.
"""

import torch
import torch.nn as nn
from torchaudio.transforms import Resample


class EEGSimpleConvArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes, in_channels : int
    sfreq : float
        Sampling rate of the input.
    width : int
        Feature maps of the embedding conv (W; paper within-subject: 85).
    n_blocks : int
        Number of two-conv blocks (K; paper within-subject: 1).
    resample_freq : int
        Rate the input is resampled to (paper within-subject: 95 Hz); no resampling if the input
        is already at or below it.
    kernel_size : int
        Kernel of every conv (S; paper within-subject: 15).
    """

    def __init__(
        self,
        n_classes:     int,
        in_channels:   int,
        sfreq:         float,
        width:         int = 85,
        n_blocks:      int = 1,
        resample_freq: int = 95,
        kernel_size:   int = 15,
    ):
        super().__init__()
        if round(sfreq) > resample_freq:
            self.resample = Resample(orig_freq=round(sfreq), new_freq=resample_freq)
        else:
            self.resample = nn.Identity()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, width, kernel_size, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(width)

        blocks, old, new = [], width, width
        for i in range(n_blocks):
            if i > 0:
                new = int(1.414 * new)
            blocks.append(nn.Sequential(
                nn.Conv1d(old, new, kernel_size, padding=pad, bias=False),
                nn.BatchNorm1d(new),
                nn.MaxPool1d(2),
                nn.ReLU(),
                nn.Conv1d(new, new, kernel_size, padding=pad, bias=False),
                nn.BatchNorm1d(new),
                nn.ReLU(),
            ))
            old = new
        self.blocks = nn.Sequential(*blocks)
        self.classifier = nn.Linear(old, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Time-averaged feature maps. Shape: (batch, final width)."""
        y = torch.relu(self.bn(self.conv(self.resample(x.contiguous()))))
        return self.blocks(y).mean(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
