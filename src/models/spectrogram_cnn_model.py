"""
SpectrogramCNNModel — Model S wrapper
--------------------------------------
Follows the same BaseNN pattern as EEGNetModel and EEGEncoderModel.
 
Usage
-----
    from src.data.data_specs import DataSpecs
    from src.models.spectrogram_cnn_model import SpectrogramCNNModel, SpectrogramCNNHParams
 
    specs  = DataSpecs(n_channels=3, n_classes=4, n_times=64*64, sfreq=1.0)
    hparams = SpectrogramCNNHParams(base_filters=32, dropout_conv=0.25, dropout_fc=0.5)
    model  = SpectrogramCNNModel(specs, hparams)
 
Note: n_channels should be 3 (RGB). n_times is unused but required by DataSpecs.
"""
 
from __future__ import annotations
from dataclasses import dataclass
 
from src.data.data_specs import DataSpecs
from src.input_adapters.image_adapter import ImageAdapter
from src.models.core.base_nn import BaseNN
from src.models.core.base_hparams import BaseHParams
from src.models.nn.architectures.spectrogram_cnn_architecture import SpectrogramCNNArchitecture
 
 
@dataclass
class SpectrogramCNNHParams(BaseHParams):
    """
    Hyperparameters for SpectrogramCNN.
 
    base_filters : int
        Filters in the first block. Doubles per block → 32, 64, 128, 256.
    dropout_conv : float
        Spatial dropout (Dropout2d) after each conv block.
    dropout_fc : float
        Standard dropout after the hidden FC layer.
    img_size : int
        Expected spatial input size. Informational only — arch works with
        any size thanks to AdaptiveAvgPool2d.
    """
    base_filters: int   = 32
    dropout_conv: float = 0.25
    dropout_fc:   float = 0.5
    img_size:     int   = 64
 
 
class SpectrogramCNNModel(BaseNN[SpectrogramCNNHParams]):
    """
    2-D CNN for RGB spectrogram classification (Model S — from scratch).
 
    Input shape expected by the Trainer: (batch, 3, img_size, img_size).
    Use with a PyTorch Dataset that returns (image_tensor, label) pairs.
 
    Quick start
    -----------
        specs   = DataSpecs(n_channels=3, n_classes=4, n_times=1, sfreq=1.0)
        model   = SpectrogramCNNModel(specs, SpectrogramCNNHParams())
        wrapper = NNWrapper(model, SingleRun(TrainerConfig(lr=1e-3, n_epochs=50)))
    """
 
    def __init__(self, specs: DataSpecs, hparams: SpectrogramCNNHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=SpectrogramCNNArchitecture(
                n_classes=specs.n_classes,
                in_channels=3,
                base_filters=hparams.base_filters,
                dropout_conv=hparams.dropout_conv,
                dropout_fc=hparams.dropout_fc,
                img_size=hparams.img_size,
            ),
            input_adapter=ImageAdapter()
        )