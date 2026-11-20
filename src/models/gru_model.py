from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.lstm_adapter import LSTMAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.gru_architecture import GRUArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class GRUHParams(BaseHParams):
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = False

class GRUModel(BaseNN[GRUHParams]):
    """
    GRU model for EEG classification.
    Input: (batch, times, channels) - via LSTMAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: GRUHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=GRUArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                hidden_size=hparams.hidden_size,
                num_layers=hparams.num_layers,
                dropout=hparams.dropout,
                bidirectional=hparams.bidirectional,
            ),
            input_adapter=LSTMAdapter(),
        )