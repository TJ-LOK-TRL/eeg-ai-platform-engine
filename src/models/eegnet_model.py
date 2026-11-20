# src/models/eegnet_model.py
from dataclasses import dataclass
from typing import Optional
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.eegnet_architecture import EEGNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class EEGNetHParams(BaseHParams):
    """
    Hyperparameters for EEGNet (Lawhern et al. 2018).

    F2 : int | None
        Pointwise filter count. None → F1 * D (original paper default).
        Set explicitly to decouple F2 from D.
        Example: F1=16, D=4, F2=16 → feat_dim=368 (professor's architecture).
        Example: F1=16, D=4, F2=None → F2=64, feat_dim=832.

    depthwise_kern : int
        Depthwise separable conv kernel length (default 16, paper default).
        Professor uses 32.

    pool1, pool2 : int
        Average pool sizes along time (defaults 4 and 8, faithful to paper).

    norm_rate : float
        Max L2 norm of each classifier unit's weights (default 0.25, as the reference).
    """
    F1:             int            = 8
    D:              int            = 2
    F2:             Optional[int]  = None   # None → F1*D
    kern_length:    int            = 64
    depthwise_kern: int            = 16
    pool1:          int            = 4
    pool2:          int            = 8
    dropout:        float          = 0.5
    norm_rate:      float          = 0.25


class EEGNetModel(BaseNN[EEGNetHParams]):
    """
    EEGNet model (Lawhern et al. 2018).
    No input permutation, pools along time axis.
    Input: (batch, 1, n_channels, n_times) — via CNN2DAdapter.

    Quick reference:
        Standard EEGNet:          EEGNetHParams(F1=8,  D=2)
        Professor's architecture: EEGNetHParams(F1=16, D=4, F2=16,
                                                kern_length=96, depthwise_kern=32)
    """

    def __init__(self, specs: DataSpecs, hparams: EEGNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EEGNetArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels,
                n_times=specs.n_times,
                F1=hparams.F1,
                D=hparams.D,
                F2=hparams.F2,
                kern_length=hparams.kern_length,
                depthwise_kern=hparams.depthwise_kern,
                pool1=hparams.pool1,
                pool2=hparams.pool2,
                dropout=hparams.dropout,
                norm_rate=hparams.norm_rate,
            ),
            input_adapter=CNN2DAdapter(),
        )