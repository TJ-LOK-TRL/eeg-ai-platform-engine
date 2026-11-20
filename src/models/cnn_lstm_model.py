# src/models/cnn_lstm_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.cnn_lstm_architecture import CNNLSTMArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class CNNLSTMHParams(BaseHParams):
    n_filters:     int   = 64
    kernel_size:   int   = 25
    n_cnn_layers:  int   = 2
    dropout:       float = 0.3
    pool_size:     int   = 4
    hidden_size:   int   = 128
    n_rnn_layers:  int   = 2
    bidirectional: bool  = False
    rnn_type:      str   = 'lstm'


class CNNLSTMModel(BaseNN[CNNLSTMHParams]):
    """CNN + LSTM for EEG — local extraction + temporal modelling."""

    def __init__(self, specs: DataSpecs, hparams: CNNLSTMHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=CNNLSTMArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                n_filters=hparams.n_filters,
                kernel_size=hparams.kernel_size,
                n_cnn_layers=hparams.n_cnn_layers,
                dropout=hparams.dropout,
                pool_size=hparams.pool_size,
                hidden_size=hparams.hidden_size,
                n_rnn_layers=hparams.n_rnn_layers,
                bidirectional=hparams.bidirectional,
                rnn_type=hparams.rnn_type,
            ),
            input_adapter=CNN1DAdapter(),
        )

