# src/models/small_cnn_model.py
from __future__ import annotations
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.image_adapter import ImageAdapter
from src.models.core.base_nn import BaseNN
from src.models.core.base_hparams import BaseHParams
from src.models.nn.architectures.small_cnn_architecture import SmallCNNArchitecture

@dataclass
class SmallCNNHParams(BaseHParams):
    dropout: float = 0.5

class SmallCNNModel(BaseNN[SmallCNNHParams]):
    """2-block CNN for topomap classification — Li et al. 2024 inspired."""
    def __init__(self, specs: DataSpecs, hparams: SmallCNNHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=SmallCNNArchitecture(
                n_classes=specs.n_classes,
                dropout=hparams.dropout,
            ),
            input_adapter=ImageAdapter(),
        )