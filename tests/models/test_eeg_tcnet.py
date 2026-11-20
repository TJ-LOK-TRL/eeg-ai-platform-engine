# tests/models/test_eeg_tcnet.py
"""EEG-TCNet: output shapes, causality of the TCN, weight constraints and short inputs."""

import numpy as np
import pytest
import torch

from src.data.data_specs import DataSpecs
from src.models.eeg_tcnet_model import EEGTCNetHParams, EEGTCNetModel
from src.models.nn.architectures.eeg_tcnet_architecture import (
    EEGTCNetArchitecture, _ClampedConv2d, _MaxNormLinear,
)


@pytest.mark.parametrize('n_channels, n_times', [(3, 64), (19, 201), (22, 1125), (128, 2001)])
def test_forward_backward_shapes(n_channels, n_times):
    torch.manual_seed(0)
    model = EEGTCNetArchitecture(n_classes=4, in_channels=n_channels).train()
    out = model(torch.randn(2, 1, n_channels, n_times))
    assert out.shape == (2, 4)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert model.extract_features(torch.randn(2, 1, n_channels, n_times)).shape == (2, 12)


def test_tcn_is_causal():
    torch.manual_seed(0)
    model = EEGTCNetArchitecture(n_classes=2, in_channels=4).eval()
    seq = torch.randn(1, 16, 20)
    out = model.tcn(seq)
    changed = seq.clone()
    changed[:, :, 12:] += 5.0
    out_changed = model.tcn(changed)
    assert out.shape == seq.shape[:1] + (12,) + seq.shape[2:]
    assert torch.equal(out[:, :, :12], out_changed[:, :, :12])
    assert not torch.equal(out[:, :, 12:], out_changed[:, :, 12:])


def test_weight_constraints_hold_after_training():
    torch.manual_seed(0)
    model = EEGTCNetArchitecture(n_classes=3, in_channels=8)
    opt = torch.optim.Adam(model.parameters(), lr=0.5)
    x, y = torch.randn(16, 1, 8, 256), torch.randint(0, 3, (16,))
    for _ in range(5):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    depthwise = next(m for m in model.modules() if isinstance(m, _ClampedConv2d))
    classifier = next(m for m in model.modules() if isinstance(m, _MaxNormLinear))
    assert depthwise.weight.abs().max() > 1.0  # lr=0.5 pushes weights past the bound between forwards
    model(x)  # the constraints are applied at the start of the forward pass
    assert depthwise.weight.abs().max() <= 1.0
    assert classifier.weight.norm(dim=1).max() <= 0.25 + 1e-5


def test_model_wrapper_builds_from_specs():
    specs = DataSpecs(n_channels=22, n_classes=4, n_times=1125, sfreq=250.0)
    model = EEGTCNetModel(specs, EEGTCNetHParams())
    x = model.input_adapter.transform(np.zeros((2, 22, 1125), dtype=np.float32))
    assert model._arch(x).shape == (2, 4)
    # the paper's 4,272 parameters (22 channels, 4 classes) also count the 176 BatchNorm running statistics
    assert sum(p.numel() for p in model._arch.parameters()) == 4096
    assert sum(b.numel() for n, b in model._arch.named_buffers() if 'running' in n) == 176


@pytest.mark.parametrize('kern_length, n_channels', [(32, 22), (33, 8), (64, 3)])
def test_front_end_matches_layers_in_sequence(kern_length, n_channels):
    # the composed front end vs self.eegnet's layer-by-layer forward, in float64: outputs,
    # gradients and BatchNorm running statistics, in training and eval mode
    torch.manual_seed(0)
    fused = EEGTCNetArchitecture(n_classes=3, in_channels=n_channels, kern_length=kern_length,
                                 eegnet_dropout=0.0).double()
    plain = EEGTCNetArchitecture(n_classes=3, in_channels=n_channels, kern_length=kern_length,
                                 eegnet_dropout=0.0).double()
    plain.load_state_dict(fused.state_dict())
    x = torch.randn(5, 1, n_channels, 640, dtype=torch.float64)
    for _ in range(2):
        a, b = fused.front_end(x), plain.eegnet(x)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
        a.square().sum().backward()
        b.square().sum().backward()
    for (n, p), q in zip(fused.eegnet.named_parameters(), plain.eegnet.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-9, atol=1e-9, msg=n)
    for (n, u), v in zip(fused.eegnet.named_buffers(), plain.eegnet.buffers()):
        torch.testing.assert_close(u, v, rtol=1e-12, atol=1e-12, msg=n)
    fused.eval(); plain.eval()
    torch.testing.assert_close(fused.front_end(x), plain.eegnet(x), rtol=0, atol=1e-10)
