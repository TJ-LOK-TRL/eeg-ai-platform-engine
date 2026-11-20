# src/models/nn/dlssnet_model.py
from dataclasses import dataclass
from src.data.data_specs import DataSpecs
from src.input_adapters.cnn1d_adapter import CNN1DAdapter
from src.models.core.base_nn import BaseNN
from src.models.nn.architectures.dlssnet_architecture import DLSSNetArchitecture
from src.models.core.base_hparams import BaseHParams


@dataclass
class DLSSNetHParams(BaseHParams):
    """Defaults are the authors' BCI2a configuration (Wang et al. 2026,
    args_zjBCIsingletrain_val.py); len_window and frame_stride are at 128 Hz and scaled to the
    data's sampling rate by the architecture."""
    len_window:    int   = 16
    frame_stride:  int   = 1
    d_model:       int   = 60
    num_heads:     int   = 1
    num_layers:    int   = 1
    d_ff_rate:     int   = 1
    low_p:         float = 0.5
    dropout:       float = 0.5
    state_classes: int   = 23


class DLSSNetModel(BaseNN[DLSSNetHParams]):
    """
    DLSSNet (Wang et al. 2026) - interpretable convolution-Transformer for EEG motor imagery.
    TRE filters irrelevant temporal frames, ABE learns state prototypes; trained with auxiliary
    reconstruction and orthonormality losses (see the architecture's aux_loss).
    Input: (batch, n_channels, n_times) — via CNN1DAdapter.
    """

    def __init__(self, specs: DataSpecs, hparams: DLSSNetHParams):
        super().__init__(
            specs=specs,
            hparams=hparams,
            arch=DLSSNetArchitecture(
                n_classes=specs.n_classes,
                n_channels=specs.n_channels,
                n_times=specs.n_times,
                sfreq=specs.sfreq,
                len_window=hparams.len_window,
                frame_stride=hparams.frame_stride,
                d_model=hparams.d_model,
                num_heads=hparams.num_heads,
                num_layers=hparams.num_layers,
                d_ff_rate=hparams.d_ff_rate,
                low_p=hparams.low_p,
                dropout=hparams.dropout,
                state_classes=hparams.state_classes,
            ),
            input_adapter=CNN1DAdapter(),
        )