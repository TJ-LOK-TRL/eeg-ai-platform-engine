# tests/models/test_eeg_simpleconv_ifnet.py
"""EEG-SimpleConv and IFNet: shapes over the benchmark's input sizes and the reference
configurations' sizes; IFNet's input is the authors' filter bank (FilterBank) of the trials."""

import numpy as np
import pytest
import torch
from scipy import signal

from src.data.data_specs import DataSpecs
from src.models.eeg_simpleconv_model import EEGSimpleConvHParams, EEGSimpleConvModel
from src.models.ifnet_model import IFNetHParams, IFNetModel
from src.models.nn.architectures.eeg_simpleconv_architecture import EEGSimpleConvArchitecture
from src.models.nn.architectures.ifnet_architecture import IFNetArchitecture

_SHAPES = [(3, 751, 250.), (19, 201, 200.), (22, 1001, 250.), (118, 351, 100.), (128, 1250, 250.)]


@pytest.mark.parametrize('model_cls, hparams_cls', [(EEGSimpleConvModel, EEGSimpleConvHParams), (IFNetModel, IFNetHParams)])
@pytest.mark.parametrize('n_channels, n_times, sfreq', _SHAPES)
def test_forward_backward(model_cls, hparams_cls, n_channels, n_times, sfreq):
    torch.manual_seed(0)
    if model_cls is IFNetModel:
        n_channels *= 2                                              # two bands of the electrodes
    model = model_cls(DataSpecs(n_channels=n_channels, n_classes=4, n_times=n_times, sfreq=sfreq), hparams_cls())
    x = model.input_adapter.transform(np.random.randn(3, n_channels, n_times).astype(np.float32))
    out = model._arch.train()(x)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in model._arch.parameters())


def test_eeg_simpleconv_reference_size():
    # within-subject BCI IV 2a configuration (W=85, K=1, S=15): 22*85*15 embedding,
    # 2 * 85*85*15 block convs, 3 BatchNorms of 85, Linear(85, 4)
    arch = EEGSimpleConvArchitecture(n_classes=4, in_channels=22, sfreq=250.)
    assert sum(p.numel() for p in arch.parameters()) == 22 * 85 * 15 + 2 * 85 * 85 * 15 + 3 * 2 * 85 + 85 * 4 + 4


def test_ifnet_reference_size_and_scaling():
    # reference config: 22 channels, 3 s at 250 Hz, F=64, kernels 63/31, pooling 125
    arch = IFNetArchitecture(n_classes=4, in_channels=22, n_times=750, sfreq=250.)
    assert [c.kernel_size[0] for c in arch.temporal] == [63, 31]
    assert arch.pool.kernel_size == (125,)
    expected = 2 * 22 * 64 + 2 * 2 * 64 + 64 * 63 + 64 * 31 + 2 * 2 * 64 + 64 * 6 * 4 + 4
    assert sum(p.numel() for p in arch.parameters()) == expected
    # 125 Hz: same time spans, kernels kept odd
    arch = IFNetArchitecture(n_classes=4, in_channels=22, n_times=375, sfreq=125.)
    assert [c.kernel_size[0] for c in arch.temporal] == [33, 17] and arch.pool.kernel_size == (62,)


def test_ifnet_input_is_the_authors_filter_bank():
    from src.preprocessing.transforms.causal_filtering import CausalBandpassFilter
    from src.preprocessing.transforms.filter_bank import FilterBank
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 5, 600))
    bank = FilterBank([CausalBandpassFilter(250., low, high, order=5) for low, high in [(4, 16), (16, 40)]])
    expected = np.concatenate([signal.lfilter(*signal.butter(N=5, Wn=band, btype='bandpass', fs=250), x)
                               for band in [(4, 16), (16, 40)]], axis=1)       # TEEGM/data/datasets.py preprocess
    assert np.array_equal(bank.transform(x), expected)
    specs = bank.output_specs(DataSpecs(n_channels=5, n_classes=2, n_times=600, sfreq=250.))
    model = IFNetModel(specs, IFNetHParams())
    assert specs.n_channels == 10 and model._arch.spatial.in_channels == 10 and model._arch.spatial.groups == 2
    with pytest.raises(ValueError, match='multiple of 2'):
        IFNetModel(DataSpecs(n_channels=5, n_classes=2, n_times=600, sfreq=250.), IFNetHParams())
