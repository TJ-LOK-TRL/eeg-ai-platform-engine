# src/models/sincnet_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.sincnet_architecture import SincNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class SincNetHParams(BaseHParams):
    n_filters:   int   = 32
    kernel_size: int   = 64
    f_min:       float = 1.0
    f_max:       float = 45.0
    pool_size:   int   = 8
    dropout:     float = 0.5


class SincNetModel(BaseNN[SincNetHParams]):
    """
    SincNet model for EEG — learnable bandpass sinc filters + depthwise spatial conv.
    Suitable for small datasets — few parameters, strong inductive bias.
    Input: (batch, 1, n_channels, n_times) — via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: SincNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=SincNetArchitecture(
                n_classes=specs.n_classes,
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                sfreq=specs.sfreq,
                n_filters=hparams.n_filters,
                kernel_size=hparams.kernel_size,
                f_min=hparams.f_min,
                f_max=hparams.f_max,
                pool_size=hparams.pool_size,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )