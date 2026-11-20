# src/models/nn/architectures/spectrogram_cnn_architecture.py
"""
SpectrogramCNNArchitecture — Model S (from scratch)
----------------------------------------------------
A standard 2-D CNN designed for EEG-derived RGB spectrogram images.

Input : (batch, 3, H, W)   — float32 in [0, 1]
Output: (batch, n_classes)  — raw logits

Architecture overview
---------------------
Four convolutional blocks, each following the pattern:
    Conv2d  →  BatchNorm2d  →  ReLU  →  Conv2d  →  BatchNorm2d  →  ReLU
    →  MaxPool2d(2×2)  →  Dropout2d

Channels:  3 → 32 → 64 → 128 → 256
Spatial:   64 → 32 → 16 → 8 → 4      (with img_size=64)

Global Average Pooling collapses the spatial dims → no FC explosion.
One hidden FC layer (256 → 128) before the classifier head.

Design choices worth mentioning in the report
---------------------------------------------
- Double conv per block (VGG-style): more non-linearity without deep pooling.
- BatchNorm after every conv: stabilises training, acts as regularisation.
- GAP instead of Flatten: drastically reduces parameters, less overfitting.
- Dropout2d on feature maps + Dropout on FC: two regularisation strategies.
- Kaiming init for all conv layers: suited for ReLU activations.
"""

from __future__ import annotations
from typing import List

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building block
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """
    Double Conv  →  BN  →  ReLU  →  MaxPool  →  Dropout2d.

    in_ch  → out_ch  → out_ch  →  pool  →  dropout
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.25,
        pool: bool = True,
    ):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# Main architecture
# ---------------------------------------------------------------------------

class SpectrogramCNNArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes : int
        Number of output classes.
    in_channels : int
        Input image channels. 3 for RGB spectrograms.
    base_filters : int
        Number of filters in the first conv block. Doubles every block.
        Default 32  →  blocks: 32, 64, 128, 256.
    dropout_conv : float
        Spatial dropout applied after each conv block. Default 0.25.
    dropout_fc : float
        Standard dropout applied after the FC hidden layer. Default 0.5.
    img_size : int
        Expected spatial size of input images (assumed square). Used only
        to compute the GAP output sanity — does not change the arch.
    """

    def __init__(
        self,
        n_classes:    int,
        in_channels:  int   = 3,
        base_filters: int   = 32,
        dropout_conv: float = 0.25,
        dropout_fc:   float = 0.5,
        img_size:     int   = 64,   # informational, kept for __repr__
    ):
        super().__init__()
        self.n_classes    = n_classes
        self.in_channels  = in_channels
        self.base_filters = base_filters
        self.img_size     = img_size

        f = base_filters  # shorthand

        # ── Convolutional backbone ─────────────────────────────────────────
        # Each block halves spatial dims via MaxPool(2×2).
        # With img_size=64:  64 → 32 → 16 → 8 → 4
        self.block1 = ConvBlock(in_channels, f,     dropout=dropout_conv)   # 64→32
        self.block2 = ConvBlock(f,           f * 2, dropout=dropout_conv)   # 32→16
        self.block3 = ConvBlock(f * 2,       f * 4, dropout=dropout_conv)   # 16→8
        self.block4 = ConvBlock(f * 4,       f * 8, dropout=dropout_conv)   # 8→4

        # ── Global Average Pooling ─────────────────────────────────────────
        # Collapses (batch, f*8, 4, 4) → (batch, f*8)
        # No matter what spatial size comes in — robust to img_size changes.
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ── Classifier head ────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(f * 8, f * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_fc),
            nn.Linear(f * 4, n_classes),
        )

        # ── Weight initialisation ──────────────────────────────────────────
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone output before classifier — shape (batch, f*8)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:  # noqa: D105
        return (
            f'SpectrogramCNNArchitecture('
            f'n_classes={self.n_classes}, '
            f'in_channels={self.in_channels}, '
            f'base_filters={self.base_filters}, '
            f'img_size={self.img_size}, '
            f'params={self.count_parameters():,})'
        )


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    model = SpectrogramCNNArchitecture(n_classes=4, img_size=64)
    print(model)

    x   = torch.randn(8, 3, 64, 64)
    out = model(x)
    print(f'Input  : {tuple(x.shape)}')
    print(f'Output : {tuple(out.shape)}')
    assert out.shape == (8, 4), 'Output shape mismatch!'

    feats = model.extract_features(x)
    print(f'Features (GAP): {tuple(feats.shape)}')
    print('OK')