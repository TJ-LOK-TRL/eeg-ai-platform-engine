from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.lstm_adapter import LSTMAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.lstm_architecture import LSTMArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class LSTMHParams(BaseHParams):
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = False



class LSTMModel(BaseNN[LSTMHParams]):
    """
    LSTM model for EEG classification.
    Input: (batch, times, channels) - via LSTMAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: LSTMHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=LSTMArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                hidden_size=hparams.hidden_size,
                num_layers=hparams.num_layers,
                dropout=hparams.dropout,
                bidirectional=hparams.bidirectional,
            ),
            input_adapter=LSTMAdapter(),
        )