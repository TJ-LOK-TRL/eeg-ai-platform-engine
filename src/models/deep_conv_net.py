# src/models/deep_conv_net.py

from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.deep_conv_net_architecture import DeepConvNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class DeepConvNetHParams(BaseHParams):
    n_filters:    tuple[int, ...] = (25, 50, 100, 200)
    filter_sizes: tuple[int, ...] = (10, 10, 10, 10)
    pool_size:    int             = 3
    pool_stride:  int             = 3
    dropout:      float           = 0.5


class DeepConvNet(BaseNN[DeepConvNetHParams]):
    """
    DeepConvNet model (Schirrmeister et al. 2017).
    Input: (batch, 1, channels, times) — via CNN2DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: DeepConvNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=DeepConvNetArchitecture(
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                n_classes=specs.n_classes,
                n_filters=hparams.n_filters,
                filter_sizes=hparams.filter_sizes,
                pool_size=hparams.pool_size,
                pool_stride=hparams.pool_stride,
                dropout=hparams.dropout,
            ),
            input_adapter=CNN2DAdapter(),
        )