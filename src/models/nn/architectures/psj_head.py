# src/models/nn/psj_head.py
"""
PSJHead — two-layer classification head faithful to professor's --use_head 1.

Structure (matches professor's EEGNet standalone with --pre_fc1_norm batchnorm_featurewise):

    backbone.extract_features(x)     →  raw features  (batch, feat_dim)
        → pre_fc1_bn  (BatchNorm1d)  ← used during TRAINING only
        → fc1         (Linear, feat_dim → n_neurons, no bias)
        → fc1_bn      (BatchNorm1d)
        → classifier  (Linear, n_neurons → n_classes, no bias)

Critical detail — PSJ bypasses pre_fc1_bn:
    The professor computes PSJ class means from RAW backbone features
    (before pre_fc1_bn). pre_fc1_bn only normalises during training.
    This is why professor's diagnostic shows backbone std=0.006, not ~1.0.

    extract_features()       → raw backbone output  (for PSJ class means)
    extract_fc1_features()   → after fc1+fc1_bn     (for PSJ logits init)
    forward()                → full pass with pre_fc1_bn active
"""

from __future__ import annotations

import copy
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn

@runtime_checkable
class ArchWithFeatures(Protocol):
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    def extract_features(self, x: torch.Tensor) -> torch.Tensor: ...

class PSJHead(nn.Module):
    """
    Two-layer classification head wrapping any backbone with extract_features.

    Parameters
    ----------
    backbone : nn.Module
        Any module implementing extract_features(x) -> Tensor.
        Deep-copied so the original arch is never mutated.
    feat_dim : int
        Output dimensionality of backbone.extract_features.
    n_neurons : int
        Size of intermediate fc1 projection (professor uses 32 for EEGNet).
    n_classes : int
        Number of output classes.
    """

    def __init__(
        self,
        backbone:  nn.Module,
        feat_dim:  int,
        n_neurons: int,
        n_classes: int,
    ) -> None:
        super().__init__()

        if not isinstance(backbone, ArchWithFeatures):
            raise TypeError(
                f'{backbone.__class__.__name__} does not implement '
                f'extract_features(x) - required by PSJHead.'
            )

        self.backbone    = copy.deepcopy(backbone)

        self.pre_fc1_ln  = nn.LayerNorm(feat_dim)
        self.pre_fc1_bn  = nn.BatchNorm1d(feat_dim, track_running_stats=True)   # active during training only
        self.fc1         = nn.Linear(feat_dim,  n_neurons, bias=False)
        self.fc1_bn      = nn.BatchNorm1d(n_neurons)
        self.classifier  = nn.Linear(n_neurons, n_classes, bias=False)

    # ------------------------------------------------------------------
    # Three levels of granularity
    # ------------------------------------------------------------------

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        RAW backbone output — before pre_fc1_bn.
        Shape: (batch, feat_dim)

        Used by PSJWrapper to compute class means for fc1 init.
        Matches professor's PSJmethod_ultra which operates on raw features.
        """
        return self.backbone.extract_features(x)

    def extract_fc1_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Output after fc1 + fc1_bn — before classifier.
        Shape: (batch, n_neurons)

        Used by PSJWrapper to compute class means for classifier init.
        Note: uses raw features → fc1 directly, matching professor's
        PSJ_ULTRA_from_fc1 which also bypasses pre_fc1_bn.
        """
        return self.fc1_bn(self.fc1(self.extract_features(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass - pre_fc1_bn is active here during training.
        Shape: (batch, n_classes)
        """
        feats = self.backbone.extract_features(x)
        feats = self.pre_fc1_bn(feats)          # normalise for training
        feats = self.fc1(feats)
        feats = self.fc1_bn(feats)
        return self.classifier(feats)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_arch(
        cls,
        arch:        nn.Module,
        n_neurons:   int,
        n_classes:   int,
        probe_input: torch.Tensor | None = None,
    ) -> 'PSJHead':
        """
        Build PSJHead from any arch, auto-detecting feat_dim via a dry run.
        probe_input defaults to (1, 1, 22, 751) — BCI-IV-2a after CNN2DAdapter.
        """
        if not isinstance(arch, ArchWithFeatures):
            raise TypeError(
                f'{arch.__class__.__name__} does not implement extract_features.'
            )

        if probe_input is None:
            probe_input = torch.zeros(1, 1, 22, 751)

        device = cls._get_device(arch)
        arch.eval()
        with torch.no_grad():
            feat_dim = arch.extract_features(probe_input.to(device)).shape[1]

        _cls = cls(
            backbone=arch,
            feat_dim=feat_dim,
            n_neurons=n_neurons,
            n_classes=n_classes,
        )

        return _cls
    
    @staticmethod
    def _get_device(module: nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            return torch.device('cpu')

    def __repr__(self) -> str:
        f = self.fc1.weight.shape
        c = self.classifier.weight.shape
        return (
            f'PSJHead(\n'
            f'  backbone    = {self.backbone.__class__.__name__},\n'
            f'  pre_fc1_bn  = BatchNorm1d({f[1]})  [training only],\n'
            f'  fc1         = {f[1]} → {f[0]},\n'
            f'  fc1_bn      = BatchNorm1d({f[0]}),\n'
            f'  classifier  = {c[1]} → {c[0]}\n'
            f')'
        )
