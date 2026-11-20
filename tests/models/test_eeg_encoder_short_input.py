# tests/models/test_eeg_encoder_short_input.py
"""
EEGEncoder's TCN left-pads sequences shorter than its two unpadded convolutions need. Inputs
long enough to skip the padding must give exactly the results of the unpadded block (same
outputs and same weights after training); shorter inputs, which used to raise, now train.
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from src.models.nn.architectures.eeg_encoder_architecture import EEGEncoderArchitecture, EEGEncoderTCNBlock

_ARCH = dict(n_windows=5, eegn_F1=16, eegn_D=2, eegn_kern_size=64, tcn_filters=32, tcn_depth=2)


def _unpadded_forward(self, x):
    out = x.transpose(1, 2)
    out = self.cn2(self.cn1(out))
    res = self.downsample(out) if self.downsample is not None else out
    for i, block in enumerate(self.blocks):
        out = block(out) + (res if i == 0 else self.blocks[i - 1](res))
        out = self.activation(out)
    return out.transpose(1, 2)


def _train(model, x, y, steps=3):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    outs = []
    for _ in range(steps):
        opt.zero_grad()
        out = model(x)
        outs.append(out.detach().clone())
        F.cross_entropy(out, y).backward()
        opt.step()
    return outs


@pytest.mark.parametrize('n_times', [392, 481, 1125])
def test_long_inputs_are_unchanged(monkeypatch, n_times):
    torch.manual_seed(0)
    model = EEGEncoderArchitecture(n_classes=3, in_channels=5, **_ARCH)
    reference = copy.deepcopy(model)
    x, y = torch.randn(6, 1, 5, n_times), torch.randint(0, 3, (6,))

    torch.manual_seed(1)
    outs = _train(model, x, y)
    with monkeypatch.context() as m:
        m.setattr(EEGEncoderTCNBlock, 'forward', _unpadded_forward)
        torch.manual_seed(1)
        ref_outs = _train(reference, x, y)

    assert all(torch.equal(a, b) for a, b in zip(outs, ref_outs))
    for (name, a), b in zip(model.state_dict().items(), reference.state_dict().values()):
        assert torch.equal(a, b), name


@pytest.mark.parametrize('n_times', [64, 201, 351])
def test_short_inputs_train(n_times):
    torch.manual_seed(0)
    model = EEGEncoderArchitecture(n_classes=3, in_channels=5, **_ARCH)
    x, y = torch.randn(6, 1, 5, n_times), torch.randint(0, 3, (6,))
    outs = _train(model, x, y)
    assert outs[0].shape == (6, 3)
    assert all(torch.isfinite(o).all() for o in outs)


def test_padding_is_on_the_left():
    torch.manual_seed(0)
    block = EEGEncoderTCNBlock(input_dim=8, depth=2, kernel_size=4, filters=8, dropout=0.0).eval()
    x = torch.randn(2, 3, 8)                                   # (batch, seq_len, input_dim)
    padded = torch.cat([torch.zeros(2, block.min_len - 3, 8), x], dim=1)
    assert torch.equal(block(x), _unpadded_forward(block, padded))
