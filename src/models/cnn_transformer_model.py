# src/models/cnn_transformer_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.cnn_transformer_architecture import CNNTransformerArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class CNNTransformerHParams(BaseHParams):
    n_filters:    int   = 64
    kernel_size:  int   = 25
    n_cnn_layers: int   = 2
    dropout:      float = 0.3
    pool_size:    int   = 4
    n_heads:      int   = 4
    n_tf_layers:  int   = 2
    d_ff:         int   = 256


class CNNTransformerModel(BaseNN[CNNTransformerHParams]):
    """CNN + Transformer for EEG — local structure + long-range dependencies."""

    def __init__(self, specs: DataSpecs, hparams: CNNTransformerHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=CNNTransformerArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                n_filters=hparams.n_filters,
                kernel_size=hparams.kernel_size,
                n_cnn_layers=hparams.n_cnn_layers,
                dropout=hparams.dropout,
                pool_size=hparams.pool_size,
                n_heads=hparams.n_heads,
                n_tf_layers=hparams.n_tf_layers,
                d_ff=hparams.d_ff,
            ),
            input_adapter=CNN1DAdapter(),
        )