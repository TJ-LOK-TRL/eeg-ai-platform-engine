# tests/training/test_max_norm.py
"""MaxNormConstraint: the weights it renormalises, when, and the hook after each optimizer step."""
from typing import ClassVar

import numpy as np
import pytest
import torch
from sklearn.preprocessing import LabelEncoder

from src.data.data_specs import DataSpecs
from src.models.shallow_convnet import ShallowConvNet, ShallowConvNetHParams
from src.training.callbacks import Callback, MaxNormConstraint
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig
from src.utils.torch_utils import cpu_only

CPU = torch.device('cpu')
SPECS = DataSpecs(n_channels=4, n_classes=2, n_times=120, sfreq=100.0)


def _data(n=24):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, 4, 120)).astype(np.float32) * 20
    return X, np.array([0, 1] * (n // 2))


class _Braindecode(Callback):
    """The constraint as braindecode applies it to its ShallowFBCSPNet: 2 on both convolutions, 0.5 on the classifier."""
    name: ClassVar[str] = 'reference_max_norm'

    def on_step_end(self, model):
        arch = model._arch
        for layer, limit in ((arch.temporal_conv, 2.0), (arch.spatial_conv, 2.0), (arch.classifier, 0.5)):
            layer.weight.data = torch.renorm(layer.weight.data, 2, 0, maxnorm=limit)

    def clone(self):
        return _Braindecode()

    def to_dict(self):
        return {}


class _Steps(Callback):
    name: ClassVar[str] = 'steps'

    def __init__(self, sink):
        self.sink = sink

    def on_step_end(self, model):
        self.sink.append(1)

    def clone(self):
        return self

    def to_dict(self):
        return {}


def _train(callbacks, n_epochs=2):
    X, y = _data()
    torch.manual_seed(0)
    model = ShallowConvNet(SPECS, ShallowConvNetHParams(temporal_kernel_size=5, pool_kernel_size=10, pool_stride=5))
    Trainer(model, CPU, TrainerConfig(n_epochs=n_epochs, batch_size=8, lr=0.05, callbacks=callbacks)).fit(X, y, LabelEncoder().fit(y))
    return model


def test_equal_to_braindecode_on_the_shallow_convnet():
    with cpu_only():
        ours = _train([MaxNormConstraint()])
        reference = _train([_Braindecode()])
    assert all(torch.equal(a, b) for a, b in zip(ours.state_dict().values(), reference.state_dict().values()))
    arch = ours._arch
    for layer, limit in ((arch.temporal_conv, 2.0), (arch.spatial_conv, 2.0), (arch.classifier, 0.5)):
        assert layer.weight.flatten(1).norm(dim=1).max() <= limit * (1 + 1e-6)


def test_the_hook_runs_once_after_every_optimizer_step():
    steps = []
    with cpu_only():
        _train([_Steps(steps)], n_epochs=2)
    assert len(steps) == 2 * 3                                       # 24 trials, batches of 8


def test_parameters_and_round_trip():
    with pytest.raises(ValueError, match='> 0'):
        MaxNormConstraint(max_norm=0)
    config = TrainerConfig(callbacks=[MaxNormConstraint(max_norm=1.0, last_max_norm=None)])
    again = TrainerConfig.from_dict(config.to_dict())
    assert again.callbacks[0] == MaxNormConstraint(max_norm=1.0, last_max_norm=None)
