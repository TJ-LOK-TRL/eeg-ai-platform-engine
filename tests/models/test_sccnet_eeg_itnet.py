# tests/models/test_sccnet_eeg_itnet.py
"""SCCNet and EEG-ITNet: shapes over the benchmark's input sizes, the paper's parameter counts,
the time-based SCCNet windows and the causality of the EEG-ITNet temporal blocks."""

import numpy as np
import pytest
import torch

from src.data.data_specs import DataSpecs
from src.models.eeg_itnet_model import EEGITNetHParams, EEGITNetModel
from src.models.nn.architectures.eeg_itnet_architecture import EEGITNetArchitecture, _InceptionBranch, _TCBlock
from src.models.nn.architectures.sccnet_architecture import SCCNetArchitecture
from src.models.sccnet_model import SCCNetHParams, SCCNetModel

_SHAPES = [(3, 751, 250.), (19, 201, 200.), (22, 1001, 250.), (118, 351, 100.), (128, 1250, 250.)]


@pytest.mark.parametrize('model_cls, hparams_cls', [(SCCNetModel, SCCNetHParams), (EEGITNetModel, EEGITNetHParams)])
@pytest.mark.parametrize('n_channels, n_times, sfreq', _SHAPES)
def test_forward_backward(model_cls, hparams_cls, n_channels, n_times, sfreq):
    torch.manual_seed(0)
    model = model_cls(DataSpecs(n_channels=n_channels, n_classes=4, n_times=n_times, sfreq=sfreq), hparams_cls())
    x = model.input_adapter.transform(np.random.randn(3, n_channels, n_times).astype(np.float32))
    out = model._arch.train()(x)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None for p in model._arch.parameters())


def test_sccnet_windows_are_in_seconds():
    for sfreq in (125., 250., 500.):
        arch = SCCNetArchitecture(n_classes=2, in_channels=22, n_times=int(4 * sfreq), sfreq=sfreq)
        assert arch.filt_conv.kernel_size[1] == int(0.1 * sfreq)
        assert arch.pool.kernel_size == (1, int(0.5 * sfreq))


def test_sccnet_matches_reference_shapes():
    # the authors' SCCNet22 at 125 Hz, 4.5 s (562 samples): 22*22+22 spatial,
    # 20*22*12+20 spatio-temporal, BN 2*(22+20), Linear(840, 4)
    arch = SCCNetArchitecture(n_classes=4, in_channels=22, n_times=562, sfreq=125.)
    conv_params = sum(p.numel() for n, p in arch.named_parameters() if not n.startswith('classifier'))
    assert conv_params == 22 * 22 + 22 + 20 * 22 * 12 + 20 + 2 * (22 + 20)
    assert arch.classifier.in_features == 840


def test_eeg_itnet_branches_and_maps():
    arch = EEGITNetArchitecture(n_classes=4, in_channels=22, n_times=375, sfreq=125.)
    assert [b[0].kernel_size[1] for b in arch.branches] == [16, 32, 64]
    assert sum(b[0].out_channels for b in arch.branches) == 14
    assert arch.reduction[0].out_channels == 14
    # 375 samples -> pool 4 -> 93 -> pool 4 -> 23 steps of 14 maps
    assert arch.classifier.in_features == 14 * 23


def test_eeg_itnet_scales_with_sfreq():
    # at 250 Hz every kernel and the first pooling double, so the temporal blocks see the same
    # number of steps as at 125 Hz
    a125 = EEGITNetArchitecture(n_classes=4, in_channels=22, n_times=375, sfreq=125.)
    a250 = EEGITNetArchitecture(n_classes=4, in_channels=22, n_times=750, sfreq=250.)
    assert [b[0].kernel_size[1] for b in a250.branches] == [32, 64, 128]
    assert a250.pool[0].kernel_size == (1, 8)
    assert a250.classifier.in_features == a125.classifier.in_features


def test_eeg_itnet_weight_constraints():
    torch.manual_seed(0)
    arch = EEGITNetArchitecture(n_classes=3, in_channels=8, n_times=500, sfreq=125.)
    opt = torch.optim.Adam(arch.parameters(), lr=0.5)
    x, y = torch.randn(16, 1, 8, 500), torch.randint(0, 3, (16,))
    for _ in range(5):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(arch(x), y).backward()
        opt.step()
    arch(x)  # the constraints are applied at the start of the forward pass
    for branch in arch.branches:
        assert branch[2].weight.flatten(1).norm(dim=1).max() <= 1.0 + 1e-5
    assert arch.classifier.weight.norm(dim=1).max() <= 0.25 + 1e-5


def test_eeg_itnet_tc_block_is_causal():
    torch.manual_seed(0)
    block = _TCBlock(channels=14, kernel_size=4, dilation=2, dropout=0.0).eval()
    x = torch.randn(1, 14, 1, 40)
    changed = x.clone()
    changed[..., 25:] += 3.0
    a, b = block(x), block(changed)
    assert torch.equal(a[..., :25], b[..., :25]) and not torch.equal(a[..., 25:], b[..., 25:])


@pytest.mark.parametrize('kernel', [16, 33, 128])
def test_eeg_itnet_branch_matches_layers_in_sequence(kernel):
    # the composed branch forward vs nn.Sequential's layer-by-layer forward, in float64: outputs,
    # gradients and BatchNorm running statistics, in training and eval mode
    torch.manual_seed(0)
    fused = _InceptionBranch(in_channels=6, n_filters=4, kernel_length=kernel).double()
    plain = _InceptionBranch(in_channels=6, n_filters=4, kernel_length=kernel).double()
    plain.load_state_dict(fused.state_dict())
    x = torch.randn(5, 1, 6, 300, dtype=torch.float64)
    for _ in range(2):
        a = fused(x)
        plain[2].constrain_()
        b = torch.nn.Sequential.forward(plain, x)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
        a.square().sum().backward()
        b.square().sum().backward()
    for (n, p), q in zip(fused.named_parameters(), plain.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-9, atol=1e-9, msg=n)
    for (n, u), v in zip(fused.named_buffers(), plain.buffers()):
        torch.testing.assert_close(u, v, rtol=1e-12, atol=1e-12, msg=n)
    fused.eval(); plain.eval()
    torch.testing.assert_close(fused(x), torch.nn.Sequential.forward(plain, x), rtol=0, atol=1e-10)
