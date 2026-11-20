# src/models/eeg_itnet_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.eeg_itnet_architecture import EEGITNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class EEGITNetHParams(BaseHParams):
    """Defaults are the paper's configuration (Salami et al. 2022)."""
    tcn_kernel_size: int   = 4
    n_reduced:       int   = 14
    dropout:         float = 0.4


class EEGITNetModel(BaseNN[EEGITNetHParams]):
    """
    EEG-ITNet (Salami et al. 2022): inception of three temporal + depthwise spatial branches,
    then four dilated causal temporal-convolution blocks.
    Input: (batch, 1, n_channels, n_times) - via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: EEGITNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EEGITNetArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels,
                n_times=specs.n_times,
                sfreq=specs.sfreq,
                tcn_kernel_size=hparams.tcn_kernel_size,
                n_reduced=hparams.n_reduced,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )
