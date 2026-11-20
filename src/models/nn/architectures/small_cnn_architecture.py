# src/models/nn/architectures/small_cnn_architecture.py
from __future__ import annotations
import torch
import torch.nn as nn

class SmallCNNArchitecture(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),              # 64 → 32
            nn.Dropout2d(dropout),

            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),              # 32 → 16
            nn.Dropout2d(dropout),
        )
        # 16 * 16 * 16 = 4096 — Flatten como no paper, sem GAP
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 16 * 16, 200),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(200, 50),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(50, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
