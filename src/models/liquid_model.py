from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.lstm_adapter import LSTMAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.liquid_architecture import LiquidArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class LiquidHParams(BaseHParams):
    reservoir_size: int = 256
    spectral_radius: float = 0.9
    input_scaling: float = 0.1
    dropout: float = 0.3
    leaking_rate: float = 0.3

class LiquidModel(BaseNN[LiquidHParams]):
    """
    Liquid State Machine model for EEG classification.
    Input: (batch, times, channels) - via LSTMAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: LiquidHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=LiquidArchitecture(
                n_channels=specs.n_channels,
                n_classes=specs.n_classes,
                reservoir_size=hparams.reservoir_size,
                spectral_radius=hparams.spectral_radius,
                input_scaling=hparams.input_scaling,
                dropout=hparams.dropout,
                leaking_rate=hparams.leaking_rate,
            ),
            input_adapter=LSTMAdapter(),
        )