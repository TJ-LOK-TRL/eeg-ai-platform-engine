# tests/models/test_shallow_conv_net.py
"""
ShallowConvNetArchitecture computes its temporal + spatial convs as one composed conv. It must be the
same function as the two convs in sequence (float64), with the same gradients and parameter names.
"""

import copy

import pytest
import torch
import torch.nn as nn

from src.models.nn.architectures.shallow_conv_net_architecture import ShallowConvNetArchitecture


def _two_conv_features(m, x):
    x = m.batch_norm(m.spatial_conv(m.temporal_conv(x)))
    x = m.pool(x ** 2)
    return m.dropout(torch.log(torch.clamp(x, min=1e-6))).flatten(1)


@pytest.mark.parametrize('n_channels,n_times', [(3, 500), (22, 300), (64, 481)])
def test_composed_conv_equals_two_convs(n_channels, n_times):
    torch.manual_seed(0)
    model = ShallowConvNetArchitecture(n_channels=n_channels, n_times=n_times, n_classes=4, dropout=0.0).double()
    x = torch.randn(6, 1, n_channels, n_times, dtype=torch.float64)
    y = torch.randint(0, 4, (6,))
    runs = []
    for features in (lambda m, x: m.extract_features(x), _two_conv_features):
        m = copy.deepcopy(model)
        logits = m.classifier(features(m, x))
        nn.CrossEntropyLoss()(logits, y).backward()
        runs.append((logits.detach(), [p.grad.clone() for p in m.parameters()], [b.clone() for b in m.buffers()]))
    (out_a, g_a, b_a), (out_b, g_b, b_b) = runs
    assert torch.allclose(out_a, out_b, rtol=1e-10, atol=1e-12)
    assert all(torch.allclose(a, b, rtol=1e-9, atol=1e-12) for a, b in zip(g_a, g_b))
    assert all(torch.allclose(a.double(), b.double(), rtol=1e-10, atol=1e-12) for a, b in zip(b_a, b_b))


def test_parameter_names_unchanged():
    model = ShallowConvNetArchitecture(n_channels=22, n_times=500, n_classes=4)
    assert {'temporal_conv.weight', 'spatial_conv.weight', 'batch_norm.running_mean', 'classifier.weight'} <= set(model.state_dict())
