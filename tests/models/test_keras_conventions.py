# tests/models/test_keras_conventions.py
"""Keras conventions of the EEGNet and EEG-TCNet references, braindecode init of ShallowConvNet."""
import math

import torch
import torch.nn as nn

from src.models.nn.architectures.eeg_tcnet_architecture import EEGTCNetArchitecture
from src.models.nn.architectures.eegnet_architecture import EEGNetArchitecture
from src.models.nn.architectures.shallow_conv_net_architecture import ShallowConvNetArchitecture
from src.models.nn.blocks.keras_conventions import keras_depthwise_glorot_uniform_


def _bound(fan_in, fan_out):
    return math.sqrt(6.0 / (fan_in + fan_out))


def test_depthwise_fans_follow_the_keras_kernel_layout():
    torch.manual_seed(0)
    weight = torch.empty(8 * 2, 1, 22, 1)               # F1=8 groups, depth multiplier 2, 22 channels
    keras_depthwise_glorot_uniform_(weight, groups=8)
    bound = _bound(22 * 8, 22 * 2)
    assert weight.abs().max() <= bound and weight.abs().max() > 0.95 * bound


def _batch_norms(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def test_eegnet_uses_keras_batch_norm_and_same_padding():
    torch.manual_seed(0)
    arch = EEGNetArchitecture(n_classes=3, in_channels=6, n_times=128).eval()
    assert all((bn.momentum, bn.eps) == (0.01, 1e-3) for bn in _batch_norms(arch))
    x = torch.randn(2, 1, 6, 128)
    # the fused front end equals the layers in sequence, with Keras 'same' padding (31 left, 32 right)
    sequential = arch.block3(arch.block2(arch.block1(x))).flatten(1)
    torch.testing.assert_close(arch.extract_features(x), sequential, rtol=1e-4, atol=1e-5)
    assert arch.block1(x).shape[-1] == 128


def test_eegnet_initialisation_bounds():
    torch.manual_seed(0)
    arch = EEGNetArchitecture(n_classes=3, in_channels=6, n_times=128, F1=8, D=2)
    depthwise = arch.block2[0].weight
    assert depthwise.abs().max() <= min(1.0, _bound(6 * 8, 6 * 2))
    assert torch.all(arch.classifier.bias == 0)


def test_eeg_tcnet_uses_keras_batch_norm_and_zero_biases():
    arch = EEGTCNetArchitecture(n_classes=4, in_channels=22)
    assert all((bn.momentum, bn.eps) == (0.01, 1e-3) for bn in _batch_norms(arch))
    biases = [m.bias for m in arch.modules() if isinstance(m, (nn.Conv1d, nn.Linear)) and m.bias is not None]
    assert biases and all(torch.all(b == 0) for b in biases)


def test_shallow_convnet_classifier_bound_uses_the_conv_classifier_fans():
    torch.manual_seed(0)
    arch = ShallowConvNetArchitecture(n_channels=22, n_times=1000, n_classes=4)
    n_pooled = arch.classifier.in_features // 40
    bound = _bound(40 * n_pooled, 4 * n_pooled)
    w = arch.classifier.weight
    assert w.abs().max() <= bound and w.abs().max() > 0.95 * bound
    assert torch.all(arch.classifier.bias == 0)
