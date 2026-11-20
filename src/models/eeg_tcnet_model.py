# src/models/eeg_tcnet_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.eeg_tcnet_architecture import EEGTCNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class EEGTCNetHParams(BaseHParams):
    """Defaults are the paper's configuration (Ingolfsson et al. 2020)."""
    F1:              int   = 8
    D:               int   = 2
    kern_length:     int   = 32
    eegnet_dropout:  float = 0.2
    tcn_depth:       int   = 2
    tcn_kernel_size: int   = 4
    tcn_filters:     int   = 12
    tcn_dropout:     float = 0.3


class EEGTCNetModel(BaseNN[EEGTCNetHParams]):
    """
    EEG-TCNet (Ingolfsson et al. 2020): EEGNet block followed by a temporal convolutional network.
    Input: (batch, 1, n_channels, n_times) - via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: EEGTCNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EEGTCNetArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels,
                F1=hparams.F1,
                D=hparams.D,
                kern_length=hparams.kern_length,
                eegnet_dropout=hparams.eegnet_dropout,
                tcn_depth=hparams.tcn_depth,
                tcn_kernel_size=hparams.tcn_kernel_size,
                tcn_filters=hparams.tcn_filters,
                tcn_dropout=hparams.tcn_dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )
