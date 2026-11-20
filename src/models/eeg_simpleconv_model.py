# src/models/eeg_simpleconv_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.eeg_simpleconv_architecture import EEGSimpleConvArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class EEGSimpleConvHParams(BaseHParams):
    """Defaults are the authors' within-subject configuration (El Ouahidi et al. 2024)."""
    width:         int = 85
    n_blocks:      int = 1
    resample_freq: int = 95
    kernel_size:   int = 15


class EEGSimpleConvModel(BaseNN[EEGSimpleConvHParams]):
    """
    EEG-SimpleConv (El Ouahidi et al. 2024): resampling, a 1D embedding conv over the electrodes,
    blocks of two 1D convs with max pooling, time averaging and a linear classifier.
    Input: (batch, channels, times) - via CNN1DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: EEGSimpleConvHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EEGSimpleConvArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels,
                sfreq=specs.sfreq,
                width=hparams.width,
                n_blocks=hparams.n_blocks,
                resample_freq=hparams.resample_freq,
                kernel_size=hparams.kernel_size,
            ),
            input_adapter=CNN1DAdapter(),
        )
