# tests/models/test_eegnet_max_norm.py
"""EEGNet keeps the reference's max-norm constraints on the depthwise filters and the classifier."""
import torch

from src.models.nn.architectures.eegnet_architecture import EEGNetArchitecture


def test_forward_projects_the_constrained_weights():
    torch.manual_seed(0)
    arch = EEGNetArchitecture(n_classes=3, in_channels=6, n_times=128, norm_rate=0.25)
    depthwise = arch.block2[0].weight
    with torch.no_grad():
        depthwise.mul_(50.0)
        arch.classifier.weight.mul_(50.0)
    arch(torch.randn(2, 1, 6, 128))
    assert depthwise.flatten(1).norm(dim=1).max() <= 1.0 + 1e-5
    assert arch.classifier.weight.norm(dim=1).max() <= 0.25 + 1e-5
