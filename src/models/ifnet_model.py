# src/models/ifnet_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.ifnet_architecture import IFNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class IFNetHParams(BaseHParams):
    """Defaults are the authors' configuration (Wang et al. 2023, config.py)."""
    n_bands:     int   = 2
    n_features:  int   = 64
    kernel_size: int   = 63
    patch_size:  int   = 125
    dropout:     float = 0.5


class IFNetModel(BaseNN[IFNetHParams]):
    """
    IFNet (Wang et al. 2023): per-band spatial 1x1 conv and depthwise temporal conv, summed across
    bands (cross-frequency interaction), GELU, 0.5 s average pooling.
    Input: (batch, n_bands * electrodes, times) - via CNN1DAdapter: the trials band-passed before
    the network (in the reference, 4-16 and 16-40 Hz causal Butterworth filters of order 5 on each
    whole trial), the bands stacked along the channels, band-major; specs.n_channels counts them all.
    """

    def __init__(self, specs: DataSpecs, hparams: IFNetHParams):
        if hparams.n_bands < 1 or specs.n_channels % hparams.n_bands:
            raise ValueError(f'IFNet takes {hparams.n_bands} bands stacked along the channels, so its '
                             f'{specs.n_channels} input channels must be a multiple of {hparams.n_bands}.')
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=IFNetArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels // hparams.n_bands,
                n_times=specs.n_times,
                sfreq=specs.sfreq,
                n_bands=hparams.n_bands,
                n_features=hparams.n_features,
                kernel_size=hparams.kernel_size,
                patch_size=hparams.patch_size,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN1DAdapter(),
        )
