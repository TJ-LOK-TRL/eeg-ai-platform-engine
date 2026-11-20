# tests/models/test_temporal_bn_depthwise.py
"""
EEGNet and EEGEncoderConvBlock compute temporal conv + BatchNorm + depthwise conv with
temporal_bn_depthwise (no (batch, F1, channels, time) intermediate). It must be the same function as
the three layers applied in sequence: checked in float64 (where rounding cannot hide a real
difference) for train-mode output, every parameter gradient, BatchNorm running statistics and
num_batches_tracked, then eval-mode output.
"""

import copy

import pytest
import torch
import torch.nn as nn

from src.models.nn.architectures.eeg_encoder_architecture import EEGEncoderConvBlock
from src.models.nn.architectures.eegnet_architecture import EEGNetArchitecture


def _eegnet_reference(model, x):
    return model.block3(model.block2(model.block1(x))).flatten(1)


def _encoder_block_reference(block, x):
    x = x.permute(0, 1, 3, 2)
    x = block.bn2(block.depthwise(block.bn1(block.conv1(x))))
    x = block.dropout1(block.avgpool1(block.activation(x)))
    x = block.bn3(block.conv2(x))
    return block.dropout2(block.avgpool2(block.activation(x)))


def _compare(model, fused_fn, reference_fn, x):
    runs = []
    for fn in (fused_fn, reference_fn):
        m = copy.deepcopy(model)
        m.train()
        out = fn(m, x)
        weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1), dtype=out.dtype)
        (out * weights).sum().backward()
        grads = [None if p.grad is None else p.grad.clone() for p in m.parameters()]
        buffers = [b.clone() for b in m.buffers()]
        m.eval()
        with torch.no_grad():
            out_eval = fn(m, x)
        runs.append((out.detach(), grads, buffers, out_eval))
    (out_a, g_a, b_a, e_a), (out_b, g_b, b_b, e_b) = runs
    close = lambda a, b: torch.allclose(a, b, rtol=1e-10, atol=1e-12)
    assert close(out_a, out_b)
    assert all((a is None and b is None) or close(a, b) for a, b in zip(g_a, g_b))
    assert all(torch.equal(a, b) if not a.is_floating_point() else close(a, b) for a, b in zip(b_a, b_b))
    assert close(e_a, e_b)


@pytest.mark.parametrize('n_channels,n_times', [(22, 250), (7, 101)])
def test_eegnet_same_function(n_channels, n_times):
    torch.manual_seed(0)
    model = EEGNetArchitecture(n_classes=4, in_channels=n_channels, n_times=n_times, dropout=0.0).double()
    x = torch.randn(4, 1, n_channels, n_times, dtype=torch.float64) * 3 + 0.5
    _compare(model, lambda m, x: m.extract_features(x), _eegnet_reference, x)


@pytest.mark.parametrize('n_channels,n_times,kern_length', [(22, 250, 64), (7, 101, 63), (5, 60, 64)])
def test_eeg_encoder_block_same_function(n_channels, n_times, kern_length):
    torch.manual_seed(0)
    block = EEGEncoderConvBlock(F1=16, D=2, kern_length=kern_length, in_chans=n_channels, dropout=0.0).double()
    x = torch.randn(4, 1, n_channels, n_times, dtype=torch.float64) * 3 + 0.5
    _compare(block, lambda m, x: m(x), _encoder_block_reference, x)


def test_parameter_names_unchanged():
    eegnet = EEGNetArchitecture(n_classes=4, in_channels=22, n_times=250)
    assert {'block1.0.weight', 'block1.1.running_mean', 'block1.1.num_batches_tracked', 'block2.0.weight'} <= set(eegnet.state_dict())
    block = EEGEncoderConvBlock(in_chans=22)
    assert {'conv1.conv.weight', 'bn1.running_var', 'depthwise.conv.weight'} <= set(block.state_dict())


def test_momentum_none_uses_cumulative_average():
    torch.manual_seed(0)
    model = EEGNetArchitecture(n_classes=2, in_channels=5, n_times=80, dropout=0.0).double()
    model.block1[1].momentum = None
    x = torch.randn(3, 1, 5, 80, dtype=torch.float64)
    _compare(model, lambda m, x: m.extract_features(x), _eegnet_reference, x)
