# src/models/efficientnet_spectrogram_model.py
"""
EfficientNetSpectrogramModel — transfer learning wrapper
---------------------------------------------------------
Follows the same BaseNN pattern as SpectrogramCNNModel.

Uses EfficientNet-B0 pretrained on ImageNet as backbone.
Recommended over SpectrogramCNNModel when training data is scarce

Usage
-----
    from src.data.data_specs import DataSpecs
    from src.models.efficientnet_spectrogram_model import (
        EfficientNetSpectrogramModel, EfficientNetSpectrogramHParams
    )

    specs  = DataSpecs(n_channels=3, n_classes=4, n_times=1, sfreq=1.0)
    hparams = EfficientNetSpectrogramHParams(dropout_fc=0.3)
    model  = EfficientNetSpectrogramModel(specs, hparams)

Note: n_channels should be 3 (RGB). n_times is unused but required by DataSpecs.
      Use lr=1e-4 for fine-tuning pretrained weights.
"""

from __future__ import annotations
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.input_adapters.imagenet_adapter import ImageNetAdapter
from src.models.core.base_nn import BaseNN
from src.models.core.base_hparams import BaseHParams
from src.models.nn.architectures.efficientnet_architecture import EfficientNetSpectrogramArchitecture


@dataclass
class EfficientNetSpectrogramHParams(BaseHParams):
    """
    Hyperparameters for EfficientNetSpectrogramModel.

    dropout_fc : float
        Dropout applied before the final classification layer.
    freeze_backbone : bool
        If True, freezes all EfficientNet backbone weights and only
        trains the classifier head. Useful for very small datasets.
        If False, fine-tunes the full network end-to-end.
    """
    dropout_fc:      float = 0.3
    freeze_backbone: bool  = False


class EfficientNetSpectrogramModel(BaseNN[EfficientNetSpectrogramHParams]):
    """
    EfficientNet-B0 pretrained on ImageNet for RGB spectrogram classification.

    Input shape expected by the Trainer: (batch, 3, H, W).

    Quick start
    -----------
        specs   = DataSpecs(n_channels=3, n_classes=4, n_times=1, sfreq=1.0)
        model   = EfficientNetSpectrogramModel(specs, EfficientNetSpectrogramHParams())
        wrapper = NNWrapper(model, SingleRun(TrainerConfig(lr=1e-4, n_epochs=150)))
    """

    def __init__(self, specs: DataSpecs, hparams: EfficientNetSpectrogramHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EfficientNetSpectrogramArchitecture(
                n_classes=specs.n_classes,
                dropout_fc=hparams.dropout_fc,
                freeze_backbone=hparams.freeze_backbone,
            ),
            input_adapter=ImageNetAdapter(),
        )