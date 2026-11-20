# tests/models/test_sincnet.py
"""
SincNetArchitecture applies spatial_conv as a kernel-1 conv1d on the sinc output's own layout (and
rectifies in place without autograd). It must be the same function as the original
spatial_conv(_apply_sinc(x)) formulation: float64 outputs, gradients, BatchNorm running stats and
eval-mode (no_grad) outputs.
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from src.models.nn.architectures.sincnet_architecture import SincNetArchitecture


def _reference_features(m, x):
    x = m.bn1(m.spatial_conv(m._apply_sinc(x)))
    return m.dropout(m.pool(F.elu(x))).flatten(1)


@pytest.mark.parametrize('n_channels,n_times', [(3, 250), (22, 300), (7, 101)])
def test_same_function_as_permute_conv2d(n_channels, n_times):
    torch.manual_seed(0)
    model = SincNetArchitecture(n_classes=4, n_channels=n_channels, n_times=n_times, sfreq=250.0, dropout=0.0).double()
    x = torch.randn(4, 1, n_channels, n_times, dtype=torch.float64)
    with torch.no_grad():
        model(x)  # materialize the LazyLinear head
    runs = []
    for features in (lambda m, x: m.extract_features(x), _reference_features):
        m = copy.deepcopy(model)
        out = features(m, x)
        (out * torch.linspace(-1, 1, out.numel(), dtype=out.dtype).reshape(out.shape)).sum().backward()
        grads = [None if p.grad is None else p.grad.clone() for p in m.parameters()]
        buffers = [b.clone() for b in m.buffers()]
        m.eval()
        with torch.no_grad():
            out_eval = features(m, x)
        runs.append((out.detach(), grads, buffers, out_eval))
    (oa, ga, ba, ea), (ob, gb, bb, eb) = runs
    close = lambda a, b: torch.allclose(a, b, rtol=1e-10, atol=1e-12)
    assert close(oa, ob) and close(ea, eb)
    assert all((a is None and b is None) or close(a, b) for a, b in zip(ga, gb))
    assert all(torch.equal(a, b) if not a.is_floating_point() else close(a, b) for a, b in zip(ba, bb))


def test_parameter_names_unchanged():
    model = SincNetArchitecture(n_classes=4, n_channels=22, n_times=500, sfreq=250.0)
    assert {'sinc_filters.f_low', 'sinc_filters.f_high', 'spatial_conv.weight', 'bn1.running_mean'} <= set(model.state_dict())
