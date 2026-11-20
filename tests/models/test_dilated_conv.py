# tests/models/test_dilated_conv.py
"""
phase_conv1d / PhaseDilatedConv1dL2 must be the same function as the dilated nn.Conv1d they replace
(checked in float64), with the same gradients and parameter names.
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from src.models.nn.architectures.eeg_encoder_architecture import EEGEncoderTCNBlock
from src.models.nn.blocks.dilated_conv import PhaseDilatedConv1dL2, phase_conv1d
from src.models.nn.blocks.l2_layers import Conv1dL2


@pytest.mark.parametrize('dilation,kernel,padding,length,groups,bias', [
    (2, 4, 6, 50, 1, False), (2, 4, 6, 51, 1, True), (4, 3, 8, 37, 1, False),
    (3, 5, 0, 40, 1, False), (2, 4, 6, 33, 5, True),
])
def test_phase_conv1d_equals_dilated_conv(dilation, kernel, padding, length, groups, bias):
    torch.manual_seed(0)
    x = torch.randn(3, 10, length, dtype=torch.float64)
    w = torch.randn(15, 10 // groups, kernel, dtype=torch.float64)
    b = torch.randn(15, dtype=torch.float64) if bias else None
    ref = F.conv1d(x, w, b, padding=padding, dilation=dilation, groups=groups)
    out = phase_conv1d(x, w, b, padding, dilation, groups)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-13)


def test_layer_same_output_and_grads():
    torch.manual_seed(0)
    ref = Conv1dL2(8, 12, 4, padding=6, dilation=2).double()
    new = PhaseDilatedConv1dL2(8, 12, 4, padding=6, dilation=2).double()
    new.load_state_dict(ref.state_dict())
    x = torch.randn(4, 8, 45, dtype=torch.float64)
    outs = []
    for layer in (ref, new):
        out = layer(x)
        (out * torch.linspace(-1, 1, out.numel(), dtype=torch.float64).reshape(out.shape)).sum().backward()
        outs.append((out.detach(), layer.conv.weight.grad.clone()))
    assert torch.allclose(outs[0][0], outs[1][0], rtol=1e-12, atol=1e-13)
    assert torch.allclose(outs[0][1], outs[1][1], rtol=1e-12, atol=1e-13)


def test_undilated_layer_unchanged():
    torch.manual_seed(0)
    layer = PhaseDilatedConv1dL2(8, 12, 4).double()
    x = torch.randn(2, 8, 30, dtype=torch.float64)
    assert torch.equal(layer(x), layer.conv(x))


def test_tcn_block_parameter_names_unchanged():
    block = EEGEncoderTCNBlock(input_dim=32, depth=2, kernel_size=4, filters=32, dropout=0.3)
    keys = set(block.state_dict())
    assert {'blocks.0.0.conv.weight', 'blocks.0.5.conv.weight'} <= keys
    assert isinstance(block.blocks[0][0], PhaseDilatedConv1dL2) and isinstance(block.blocks[0][0], Conv1dL2)
