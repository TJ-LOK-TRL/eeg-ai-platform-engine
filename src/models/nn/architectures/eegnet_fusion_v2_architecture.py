# src/models/nn/architectures/eegnet_fusion_v2_architecture.py
import torch
import torch.nn as nn

class _FusionBranch(nn.Module):
    """Single EEGNet branch for FusionV2 - follows paper exactly."""
    def __init__(self, F1: int, kern: int, n_channels: int, dropout: float, D: int = 2):
        super().__init__()
        F2 = F1 * D
        self.temporal  = nn.Conv2d(1, F1, (1, kern), padding='same', bias=False)
        self.bn1       = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False)
        self.bn2       = nn.BatchNorm2d(F1*D)
        self.act       = nn.ELU()
        self.pool1     = nn.AvgPool2d((1, 4))
        self.drop1     = nn.Dropout(dropout)
        self.separable = nn.Conv2d(F1*D, F2, (1, 16), padding='same', bias=False)
        self.bn3       = nn.BatchNorm2d(F2)
        self.pool2     = nn.AvgPool2d((1, 8))
        self.drop2     = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, n_channels, n_times)
        x = self.bn1(self.temporal(x))
        x = self.bn2(self.depthwise(x))
        x = self.act(x)
        x = self.drop1(self.pool1(x))
        x = self.bn3(self.separable(x))
        x = self.act(x)
        x = self.drop2(self.pool2(x))
        x = x.mean(dim=-1, keepdim=True) # global average over time
        return x.flatten(1)

class EEGNetFusionV2Architecture(nn.Module):
    """
    EEGNet Fusion V2 (Chowdhury et al.) - 5 parallel EEGNet branches
    with different temporal kernel sizes, concatenated before classification.
    Input:  (batch, 1, n_channels, n_times) - via CNN2DAdapter
    Output: (batch, n_classes)
    """

    BRANCH_CONFIGS = [
        {'F1': 8,   'kern': 64},
        {'F1': 16,  'kern': 80},
        {'F1': 32,  'kern': 96},
        {'F1': 64,  'kern': 112},
        {'F1': 128, 'kern': 128},
    ]

    def __init__(
        self,
        n_classes:  int,
        n_channels: int,
        n_times:    int,
        D:          int   = 2,
        pool_size:  int   = 7,
        dropout:    float = 0.5,
    ):
        super().__init__()
        #self.branches = nn.ModuleList([
        #    ConvBlock(
        #        F1=cfg['F1'],
        #        kern_length=cfg['kern'],
        #        pool_size=pool_size,
        #        D=D,
        #        in_chans=n_channels,
        #        dropout=dropout,
        #    )
        #    for cfg in self.BRANCH_CONFIGS
        #])

        self.branches = nn.ModuleList([
            _FusionBranch(cfg['F1'], cfg['kern'], n_channels, dropout, D)
            for cfg in self.BRANCH_CONFIGS
        ])

        # compute flatten size dynamically
        dummy: torch.Tensor = torch.zeros(1, 1, n_channels, n_times)
        with torch.no_grad():
            branch_sizes = [b(dummy).flatten(1).shape[1] for b in self.branches]
        total_features: int = sum(branch_sizes)

        self.classifier = nn.Sequential(
            nn.Linear(total_features, n_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract concatenated features from all 5 branches.
        Shape: (batch, sum of branch feature dims)
        """
        return torch.cat([b(x).flatten(1) for b in self.branches], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))