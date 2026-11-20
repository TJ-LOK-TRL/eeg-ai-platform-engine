from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.shallow_conv_net_architecture import ShallowConvNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class ShallowConvNetHParams(BaseHParams):
    n_temporal_filters:  int   = 40
    temporal_kernel_size: int  = 25
    pool_kernel_size:    int   = 75
    pool_stride:         int   = 15
    dropout:             float = 0.5


class ShallowConvNet(BaseNN[ShallowConvNetHParams]):
    """
    ShallowConvNet model (Schirrmeister et al. 2017).
    Input: (batch, 1, channels, times) - via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: ShallowConvNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=ShallowConvNetArchitecture(
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                n_classes=specs.n_classes,
                n_temporal_filters=hparams.n_temporal_filters,
                temporal_kernel_size=hparams.temporal_kernel_size,
                pool_kernel_size=hparams.pool_kernel_size,
                pool_stride=hparams.pool_stride,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )