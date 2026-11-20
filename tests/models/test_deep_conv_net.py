# tests/models/test_deep_conv_net.py
"""
DeepConvNetArchitecture computes block 0's temporal + spatial convs as one composed conv.
It must be the same function as applying the two convs in sequence (checked in float64, where
rounding cannot hide a real difference), with the same gradients and the same parameter names
(so saved state_dicts and checkpoints still load).
"""

import pytest
import torch
import torch.nn as nn

from src.models.nn.architectures.deep_conv_net_architecture import DeepConvNetArchitecture


def _two_conv_features(model, x):
    return model.blocks(x).flatten(1)


@pytest.mark.parametrize('n_channels,n_times', [(3, 500), (22, 500), (64, 481)])
def test_composed_conv_equals_two_convs(n_channels, n_times):
    torch.manual_seed(0)
    model = DeepConvNetArchitecture(n_channels=n_channels, n_times=n_times, n_classes=4, dropout=0.0).double()
    x = torch.randn(8, 1, n_channels, n_times, dtype=torch.float64)
    y = torch.randint(0, 4, (8,))

    grads = []
    for features in (model.extract_features, lambda x: _two_conv_features(model, x)):
        model.zero_grad()
        logits = model.classifier(features(x))
        nn.CrossEntropyLoss()(logits, y).backward()
        grads.append((logits.detach(), [p.grad.clone() for p in model.parameters()]))

    (out_a, g_a), (out_b, g_b) = grads
    assert torch.allclose(out_a, out_b, rtol=1e-10, atol=1e-12)
    for a, b in zip(g_a, g_b):
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_parameter_names_unchanged():
    model = DeepConvNetArchitecture(n_channels=22, n_times=500, n_classes=4)
    names = list(model.state_dict())
    assert names[:2] == ['blocks.0.0.weight', 'blocks.0.1.weight']
    assert model.blocks[0][0].weight.shape == (25, 1, 1, 10)
    assert model.blocks[0][1].weight.shape == (25, 25, 22, 1)


def test_output_shape_and_feat_dim():
    model = DeepConvNetArchitecture(n_channels=13, n_times=500, n_classes=3)
    x = torch.randn(5, 1, 13, 500)
    assert model(x).shape == (5, 3)
    assert model.extract_features(x).shape == (5, model.feat_dim)
