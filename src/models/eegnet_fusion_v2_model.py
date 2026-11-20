# src/models/eegnet_fusion_v2_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.eegnet_fusion_v2_architecture import EEGNetFusionV2Architecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class EEGNetFusionV2HParams(BaseHParams):
    D:         int   = 2
    pool_size: int   = 7
    dropout:   float = 0.5


class EEGNetFusionV2Model(BaseNN[EEGNetFusionV2HParams]):
    """
    EEGNet Fusion V2 - 5 parallel EEGNet branches with different kernel sizes.
    Input: (batch, 1, n_channels, n_times) - via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: EEGNetFusionV2HParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EEGNetFusionV2Architecture(
                n_classes=specs.n_classes,
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                D=hparams.D,
                pool_size=hparams.pool_size,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )