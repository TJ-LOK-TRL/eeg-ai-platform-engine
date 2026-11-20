# tests/training/test_batchnorm_recalibration.py
"""The after-training epoch hook, eval_view, and BatchNormRecalibration."""
from typing import ClassVar, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder

import pytest

from src.augmentation.mixup import MixupAugmentation
from src.data.data_specs import DataSpecs
from src.models.eegnet_model import EEGNetHParams, EEGNetModel
from src.augmentation.random_crop import RandomCropAugmentation
from src.training.callbacks import AugmentationCallback, BatchNormRecalibration, Callback, LoggerCallback
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig

CPU = torch.device('cpu')


class _Adapter:
    def transform(self, X):
        return torch.from_numpy(np.asarray(X, dtype=np.float32))


class _Net(nn.Module):
    """Conv -> BatchNorm -> ... : the first BatchNorm's input is linear in the trial."""

    def __init__(self, n_times=32):
        super().__init__()
        self.input_adapter = _Adapter()
        self.specs = DataSpecs(n_channels=3, n_classes=2, n_times=n_times, sfreq=32.0)
        self.conv = nn.Conv1d(3, 4, 5)
        self.norm = nn.BatchNorm1d(4)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(4 * (n_times - 4), 2)

    def forward(self, x):
        return self.head(self.drop(torch.relu(self.norm(self.conv(x)))).flatten(1))


def _data(n=64, n_times=32, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3, n_times)).astype(np.float32)
    return X, np.array([0, 1] * (n // 2))


def _fit(callbacks, X, y, X_val=None, y_val=None, n_epochs=3, n_times=32):
    torch.manual_seed(0)
    model = _Net(n_times)
    config = TrainerConfig(n_epochs=n_epochs, batch_size=16, callbacks=[LoggerCallback(every_n_epochs=100), *callbacks])
    Trainer(model, CPU, config).fit(X, y, LabelEncoder().fit(y), X_val, y_val)
    return model


class _Events(Callback):
    name: ClassVar[str] = 'events'

    def __init__(self, sink):
        self.sink = sink

    def on_batch_start(self, X, y):
        self.sink.append('batch')
        return X, y

    def on_train_epoch_end(self, epoch, context):
        self.sink.append('train_epoch_end')

    def on_epoch_end(self, epoch, logs):
        self.sink.append('epoch_end')
        return False

    def clone(self):
        return _Events(self.sink)

    def to_dict(self):
        return {}


def test_the_hook_runs_after_the_training_batches_and_before_the_validation():
    X, y = _data(n=32)
    events: List[str] = []
    torch.manual_seed(0)
    model = _Net()
    model.register_forward_hook(lambda m, i, o: None if m.training else events.append('validation'))
    config = TrainerConfig(n_epochs=2, batch_size=16, callbacks=[_Events(events)])
    Trainer(model, CPU, config).fit(X, y, LabelEncoder().fit(y), X, y)
    assert events == ['batch', 'batch', 'train_epoch_end', 'validation', 'epoch_end'] * 2


def test_eval_view_is_the_fixed_crop_and_no_mixing():
    X = torch.randn(8, 3, 40)
    callback = AugmentationCallback([RandomCropAugmentation(window_size=30, eval_start=4), MixupAugmentation(n_classes=2)])
    assert torch.equal(callback.eval_view(X), X[:, :, 4:34])
    assert torch.equal(BatchNormRecalibration().eval_view(X), X)


def test_the_statistics_are_those_of_the_training_trials_as_evaluated():
    X, _ = _data(n=200, n_times=40)
    model = _Net(n_times=30).train()
    model.norm.running_mean.fill_(5.0)
    crop = AugmentationCallback([RandomCropAugmentation(window_size=30, eval_start=6)])
    X_t = torch.from_numpy(X)
    rng_before = torch.get_rng_state()
    BatchNormRecalibration().on_train_epoch_end(0, {'model': model, 'X_train': X_t, 'X_val': None, 'callbacks': [crop]})
    assert torch.equal(torch.get_rng_state(), rng_before)              # nothing random ran
    with torch.no_grad():
        z = model.conv(X_t[:, :, 6:36])
    assert torch.allclose(model.norm.running_mean, z.mean(dim=(0, 2)), atol=1e-6)
    assert torch.allclose(model.norm.running_var, z.var(dim=(0, 2), unbiased=True), rtol=1e-5)
    assert model.norm.momentum == 0.1 and all(m.training for m in model.modules())


def test_training_is_unchanged_only_the_statistics_differ():
    X, y = _data()
    plain = _fit([], X, y).state_dict()
    recalibrated = _fit([BatchNormRecalibration()], X, y).state_dict()
    statistics = {'norm.running_mean', 'norm.running_var', 'norm.num_batches_tracked'}
    assert all(torch.equal(plain[k], recalibrated[k]) for k in plain if k not in statistics)
    assert not torch.equal(plain['norm.running_var'], recalibrated['norm.running_var'])


def test_after_mixup_the_variance_is_that_of_real_trials():
    X, y = _data(n=128)

    def variance_ratio(callbacks):
        model = _fit([AugmentationCallback([MixupAugmentation(n_classes=2)]), *callbacks], X, y, n_epochs=4).eval()
        with torch.no_grad():
            real = model.conv(torch.from_numpy(X)).var(dim=(0, 2), unbiased=True)
        return (model.norm.running_var / real).mean().item()

    assert variance_ratio([]) < 0.85                      # mixed batches: about 2/3 of the variance
    assert abs(variance_ratio([BatchNormRecalibration()]) - 1.0) < 1e-4


def test_the_statistics_do_not_depend_on_the_order_of_the_trials():
    # three groups of 300 trials, each with its own offset, arriving in order (e.g. sessions)
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.standard_normal((300, 3, 32)) + shift for shift in (-2.0, 0.0, 2.0)]).astype(np.float32)
    model = _Net().train()
    BatchNormRecalibration().on_train_epoch_end(0, {'model': model, 'X_train': torch.from_numpy(X), 'X_val': None,
                                                    'callbacks': []})
    with torch.no_grad():
        z = model.conv(torch.from_numpy(X))
    ratio = model.norm.running_var / z.var(dim=(0, 2), unbiased=True)
    assert torch.all((ratio > 0.98) & (ratio < 1.02))


def test_a_failure_leaves_the_model_as_it_was():
    class Failing(_Net):
        def forward(self, x):
            if self.norm.training and not self.training:
                raise RuntimeError('out of memory')
            return super().forward(x)

    model = Failing().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(RuntimeError, match='out of memory'):
        BatchNormRecalibration().on_train_epoch_end(0, {'model': model, 'X_train': torch.randn(8, 3, 32), 'X_val': None,
                                                        'callbacks': []})
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert model.norm.momentum == 0.1 and all(m.training for m in model.modules())


def test_a_model_that_renorms_its_weights_in_forward_trains_unchanged_without_validation():
    specs = DataSpecs(n_channels=4, n_classes=2, n_times=128, sfreq=128.0)
    X, y = np.random.default_rng(1).standard_normal((48, 4, 128)).astype(np.float32), np.array([0, 1] * 24)

    def fit(callbacks):
        torch.manual_seed(0)
        model = EEGNetModel(specs, EEGNetHParams())
        config = TrainerConfig(n_epochs=3, batch_size=16, callbacks=[AugmentationCallback([MixupAugmentation(2)]), *callbacks])
        Trainer(model, CPU, config).fit(X, y, LabelEncoder().fit(y))
        return model.state_dict()

    plain, recalibrated = fit([]), fit([BatchNormRecalibration()])
    statistics = {k for k in plain if 'running_' in k or 'num_batches_tracked' in k}
    assert statistics and all(torch.equal(plain[k], recalibrated[k]) for k in plain if k not in statistics)

