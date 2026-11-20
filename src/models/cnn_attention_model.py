# src/models/cnn_attention_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.cnn_attention_architecture import CNNAttentionArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class CNNAttentionHParams(BaseHParams):
    n_filters:     int   = 64
    kernel_size:   int   = 25
    n_layers:      int   = 3
    dropout:       float = 0.3
    pool_size:     int   = 4
    n_heads:       int   = 4
    n_attn_layers: int   = 2


class CNNAttentionModel(BaseNN[CNNAttentionHParams]):
    """CNN + Self-Attention for EEG — local patterns + temporal highlighting."""

    def __init__(self, specs: DataSpecs, hparams: CNNAttentionHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=CNNAttentionArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                n_filters=hparams.n_filters,
                kernel_size=hparams.kernel_size,
                n_layers=hparams.n_layers,
                dropout=hparams.dropout,
                pool_size=hparams.pool_size,
                n_heads=hparams.n_heads,
                n_attn_layers=hparams.n_attn_layers,
            ),
            input_adapter=CNN1DAdapter(),
        )