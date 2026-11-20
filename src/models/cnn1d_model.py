from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.cnn1d_architecture import CNN1DArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class CNN1DHParams(BaseHParams):
    n_filters: int = 64
    kernel_size: int = 25
    n_layers: int = 3
    dropout: float = 0.3
    pool_size: int = 4

class CNN1DModel(BaseNN[CNN1DHParams]):
    """
    1D CNN model for EEG classification.
    Input: (batch, channels, times) - via CNN1DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: CNN1DHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=CNN1DArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                n_filters=hparams.n_filters,
                kernel_size=hparams.kernel_size,
                n_layers=hparams.n_layers,
                dropout=hparams.dropout,
                pool_size=hparams.pool_size,
            ),
            input_adapter=CNN1DAdapter(),
        )