# src/models/bilstm_gasparini_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.lstm_adapter import LSTMAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.bilstm_gasparini_architecture import BiLSTMGaspariniArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class BiLSTMGaspariniHParams(BaseHParams):
    hidden_size:   int   = 128
    num_layers:    int   = 2
    rnn_dropout:   float = 0.3
    dense_size:    int   = 64
    head_dropout:  float = 0.3
    bidirectional: bool  = True


class BiLSTMGaspariniModel(BaseNN[BiLSTMGaspariniHParams]):
    """
    Gasparini, Cazzaniga & Saibene (AIxHMI 2022) BiLSTM - see
    src/models/nn/architectures/bilstm_gasparini_architecture.py for details.
    """

    def __init__(self, specs: DataSpecs, hparams: BiLSTMGaspariniHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=BiLSTMGaspariniArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                hidden_size=hparams.hidden_size,
                num_layers=hparams.num_layers,
                rnn_dropout=hparams.rnn_dropout,
                dense_size=hparams.dense_size,
                head_dropout=hparams.head_dropout,
                bidirectional=hparams.bidirectional,
            ),
            input_adapter=LSTMAdapter(),
        )
