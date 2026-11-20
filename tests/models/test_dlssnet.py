# tests/models/test_dlssnet.py
"""
DLSSNet's max-norm convolution renormalizes its weight in place (copy_) instead of reassigning
weight.data, so the parameter keeps its storage and the training step can be CUDA-graph captured.
The values must be exactly those of the reassignment version, over several optimizer steps.
"""

import copy

import numpy as np
import pytest
import torch

from src.data.data_specs import DataSpecs
from src.models.dlssnet_model import DLSSNetHParams, DLSSNetModel
from src.models.nn.architectures.dlssnet_architecture import Conv2dWithConstraint, DLSSNetArchitecture
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig


def _reassigning_forward(self, x):
    self.weight.data = torch.renorm(self.weight.data, p=self.p, dim=0, maxnorm=self.max_norm)
    return torch.nn.Conv2d.forward(self, x)


def _train(model, steps, x, y):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    return model


def test_in_place_renorm_matches_reassignment(monkeypatch):
    torch.manual_seed(0)
    model = DLSSNetArchitecture(n_classes=2, n_channels=6, n_times=120, sfreq=128., num_layers=2, dropout=0.0)
    x = torch.randn(8, 6, 120) * 5
    y = torch.randint(0, 2, (8,))
    reference = copy.deepcopy(model)

    torch.manual_seed(1)
    _train(model, 5, x, y)
    with monkeypatch.context() as m:
        m.setattr(Conv2dWithConstraint, 'forward', _reassigning_forward)
        torch.manual_seed(1)
        _train(reference, 5, x, y)

    for (name, a), b in zip(model.state_dict().items(), reference.state_dict().values()):
        assert torch.equal(a, b), name


def test_weight_keeps_its_storage():
    torch.manual_seed(0)
    model = DLSSNetArchitecture(n_classes=2, n_channels=6, n_times=120, sfreq=128., num_layers=1)
    convs = [m for m in model.modules() if isinstance(m, Conv2dWithConstraint)]
    with torch.no_grad():
        for conv in convs:
            conv.weight.mul_(10)  # force the max-norm to act
    pointers = [c.weight.data_ptr() for c in convs]
    model(torch.randn(4, 6, 120))
    assert [c.weight.data_ptr() for c in convs] == pointers
    assert all(c.weight.norm(p=c.p, dim=(1, 2, 3)).max() <= c.max_norm + 1e-5 for c in convs)


@pytest.mark.parametrize('n_channels, n_times, sfreq', [(3, 751, 250.), (22, 438, 128.), (22, 1001, 250.), (62, 351, 100.)])
def test_forward_backward_with_aux_loss(n_channels, n_times, sfreq):
    torch.manual_seed(0)
    model = DLSSNetModel(DataSpecs(n_channels=n_channels, n_classes=4, n_times=n_times, sfreq=sfreq), DLSSNetHParams())
    x = model.input_adapter.transform(np.random.randn(3, n_channels, n_times).astype(np.float32))
    arch = model._arch.train()
    out = arch(x)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    aux = arch.aux_loss()
    assert aux.ndim == 0 and torch.isfinite(aux) and aux > 0
    (out.sum() + aux).backward()
    # the decoder only learns through the reconstruction loss
    assert all(p.grad is not None for p in arch.decoder.parameters())


def test_bci2a_configuration_and_time_scaling():
    # authors' BCI2a config at 128 Hz: window 16, stride 1; at 250 Hz the same 125 ms window
    a128 = DLSSNetArchitecture(n_classes=4, n_channels=22, n_times=438, sfreq=128.)
    a250 = DLSSNetArchitecture(n_classes=4, n_channels=22, n_times=855, sfreq=250.)
    conv128, conv250 = a128.embedding.temporal_conv[0], a250.embedding.temporal_conv[0]
    assert (conv128.kernel_size[1], conv128.stride[1]) == (16, 1)
    assert (conv250.kernel_size[1], conv250.stride[1]) == (31, 2)
    assert a128.head.summary.shape == (1, 23, 60) and len(a128.layers) == 1
    assert a128.posenc.pe.shape[1] == 438 and a250.posenc.pe.shape[1] == 428


def test_trainer_adds_the_aux_loss():
    torch.manual_seed(0)
    model = DLSSNetModel(DataSpecs(n_channels=4, n_classes=2, n_times=128, sfreq=128.), DLSSNetHParams())
    trainer = Trainer(model._arch, torch.device('cpu'), TrainerConfig(l2_scale=0.0, label_smoothing=0.0))
    assert trainer._aux_modules == [model._arch]
    x, y = torch.randn(5, 4, 128), torch.randint(0, 2, (5,))
    torch.manual_seed(1)
    loss, logits = trainer._train_loss(x, y, torch.nn.CrossEntropyLoss())
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, y) + model._arch.aux_loss())
