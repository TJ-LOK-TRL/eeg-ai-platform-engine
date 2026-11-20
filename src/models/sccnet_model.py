# src/models/sccnet_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.sccnet_architecture import SCCNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class SCCNetHParams(BaseHParams):
    """Defaults are the paper's configuration (Wei et al. 2019)."""
    n_spatial: int   = 22
    n_smooth:  int   = 20
    dropout:   float = 0.5


class SCCNetModel(BaseNN[SCCNetHParams]):
    """
    SCCNet (Wei et al. 2019): spatial component conv, 0.1 s spatio-temporal conv, square,
    0.5 s average pooling and log (a learned band-power estimate).
    Input: (batch, 1, n_channels, n_times) - via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: SCCNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=SCCNetArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels,
                n_times=specs.n_times,
                sfreq=specs.sfreq,
                n_spatial=hparams.n_spatial,
                n_smooth=hparams.n_smooth,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )
