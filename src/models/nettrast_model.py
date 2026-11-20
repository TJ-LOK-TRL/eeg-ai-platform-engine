# src/models/nettrast_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.nettrast_architecture import NetTraSTArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class NetTraSTHParams(BaseHParams):
    # defaults match the paper's Thinking Out Loud config (Table IV)
    n_kernels:     int   = 128
    kernel_size:   int   = 3
    n_heads:       int   = 4
    ff_scale:      int   = 2
    branch_layers: int   = 3
    fusion_layers: int   = 5
    linear_dim:    int   = 128
    dropout:       float = 0.1
    positional_encoding: bool = True


class NetTraSTModel(BaseNN[NetTraSTHParams]):
    """
    NetTraST (Gallo & Corchs, IJCNN 2024) - dual-branch Conv1D+Transformer,
    reproducing spatial and temporal EEG "words" as two token sequences.
    See src/models/nn/architectures/nettrast_architecture.py for details.
    """

    def __init__(self, specs: DataSpecs, hparams: NetTraSTHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=NetTraSTArchitecture(
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                n_classes=specs.n_classes,
                n_kernels=hparams.n_kernels,
                kernel_size=hparams.kernel_size,
                n_heads=hparams.n_heads,
                ff_scale=hparams.ff_scale,
                branch_layers=hparams.branch_layers,
                fusion_layers=hparams.fusion_layers,
                linear_dim=hparams.linear_dim,
                dropout=hparams.dropout,
                positional_encoding=hparams.positional_encoding,
            ),
            input_adapter=CNN1DAdapter(),
        )
