# src/models/nn/architectures/efficientnet_architecture.py
"""
EfficientNetSpectrogramArchitecture
------------------------------------
EfficientNet-B0 pretrained on ImageNet adapted for EEG spectrogram classification.

Input : (batch, 3, H, W)  — float32 in [0, 1]
Output: (batch, n_classes) — raw logits
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class EfficientNetSpectrogramArchitecture(nn.Module):
    """
    Parameters
    ----------
    n_classes : int
        Number of output classes.
    dropout_fc : float
        Dropout applied before the final linear layer. Default 0.3.
    freeze_backbone : bool
        If True, freezes all backbone weights — only the classifier trains.
        Useful for very small datasets. Default False.
    """

    def __init__(
        self,
        n_classes:       int,
        dropout_fc:      float = 0.3,
        freeze_backbone: bool  = False,
    ):
        super().__init__()

        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

        if freeze_backbone:
            for param in backbone.features.parameters():
                param.requires_grad = False

        in_features: int = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_fc, inplace=True),
            nn.Linear(in_features, n_classes),
        )

        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone output before classifier — shape (batch, 1280)."""
        return self.model.features(x).flatten(1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)