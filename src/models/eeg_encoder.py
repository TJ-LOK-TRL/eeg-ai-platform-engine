# src/models/eeg_encoder_model.py
from dataclasses import dataclass
from typing import Literal
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn2d_adapter import CNN2DAdapter
from src.models.nn.architectures.eeg_encoder_architecture import EEGEncoderArchitecture
from src.models.core.base_nn import BaseNN
from src.models.core.base_hparams import BaseHParams


@dataclass
class EEGEncoderHParams(BaseHParams):
    n_windows:         int   = 5
    eegn_F1:           int   = 16
    eegn_D:            int   = 2
    eegn_kern_size:    int   = 64
    eegn_pool_size:    int   = 7
    eegn_dropout:      float = 0.5
    eegn_weight_decay: float = 0.009
    tcn_depth:         int   = 2
    tcn_kernel_size:   int   = 4
    tcn_filters:       int   = 32
    tcn_dropout:       float = 0.3
    tcn_weight_decay:  float = 0.009
    fuse: Literal['average', 'concat'] = 'average'


class EEGEncoderModel(BaseNN[EEGEncoderHParams]):
    """
    EEGEncoder model — EEGNet ConvBlock + N parallel DSTS blocks.
    Training is delegated to NNWrapper + Trainer.
    """

    def __init__(self, specs: DataSpecs, hparams: EEGEncoderHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=EEGEncoderArchitecture(
                n_classes=specs.n_classes,
                in_channels=specs.n_channels,
                n_windows=hparams.n_windows,
                eegn_F1=hparams.eegn_F1,
                eegn_D=hparams.eegn_D,
                eegn_kern_size=hparams.eegn_kern_size,
                eegn_pool_size=hparams.eegn_pool_size,
                eegn_dropout=hparams.eegn_dropout,
                eegn_weight_decay=hparams.eegn_weight_decay,
                tcn_depth=hparams.tcn_depth,
                tcn_kernel_size=hparams.tcn_kernel_size,
                tcn_filters=hparams.tcn_filters,
                tcn_dropout=hparams.tcn_dropout,
                tcn_weight_decay=hparams.tcn_weight_decay,
                fuse=hparams.fuse,
            ),
            input_adapter=CNN2DAdapter(),
        )