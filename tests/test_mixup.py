# tests/test_mixup.py
"""MixupAugmentation: the mixed batch, its labels as class distributions, and training with them."""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder

from src.augmentation.mixup import MixupAugmentation
from src.data.data_specs import DataSpecs
from src.models.cnn1d_model import CNN1DHParams, CNN1DModel
from src.preprocessing.yaml.loader import PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector
from src.training.callbacks import AugmentationCallback, Callback, EarlyStoppingCallback
from src.training.trainer import Trainer
from src.training.trainer_config import TrainerConfig
from src.utils.torch_utils import cpu_only

AutoDiscoveryRegistry.discover()


def _batch(n=16, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 32, generator=g), torch.randint(0, n_classes, (n,), generator=g)


class TestTransform:
    def test_mixes_each_trial_with_its_pair_and_the_labels_alike(self):
        X, y = _batch()
        torch.manual_seed(5)
        X_mix, y_mix = MixupAugmentation(n_classes=4).transform(X, y)
        torch.manual_seed(5)
        lam = float(torch.distributions.Beta(1.0, 1.0).sample())
        perm = torch.randperm(len(X))
        assert torch.equal(X_mix, lam * X + (1 - lam) * X[perm])
        one_hot = F.one_hot(y, 4).float()
        assert torch.equal(y_mix, lam * one_hot + (1 - lam) * one_hot[perm])
        assert y_mix.shape == (16, 4) and torch.allclose(y_mix.sum(dim=1), torch.ones(16))

    def test_the_loss_is_the_authors_mix_of_two_losses(self):
        X, y = _batch()
        logits = torch.randn(16, 4)
        torch.manual_seed(1)
        _, y_mix = MixupAugmentation(n_classes=4).transform(X, y)
        torch.manual_seed(1)
        lam = float(torch.distributions.Beta(1.0, 1.0).sample())
        perm = torch.randperm(len(X))
        for smoothing in (0.0, 0.1):
            criterion = torch.nn.CrossEntropyLoss(label_smoothing=smoothing)
            authors = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[perm])
            assert criterion(logits, y_mix).item() == pytest.approx(authors.item(), abs=1e-6)

    def test_labels_already_mixed_are_mixed_again(self):
        X, y = _batch()
        aug = MixupAugmentation(n_classes=4, alpha=0.4)
        X1, y1 = aug.transform(X, y)
        X2, y2 = aug.transform(X1, y1)
        assert y2.shape == (16, 4) and torch.allclose(y2.sum(dim=1), torch.ones(16))

    def test_rejects_bad_parameters_and_numpy(self):
        with pytest.raises(ValueError):
            MixupAugmentation(n_classes=1)
        with pytest.raises(ValueError):
            MixupAugmentation(n_classes=4, alpha=0.0)
        X, y = _batch()
        with pytest.raises(TypeError, match='torch tensors'):
            MixupAugmentation(n_classes=4).transform(X.numpy(), y.numpy())


class TestOnlineOnly:
    def test_as_a_split_step_it_raises(self):
        X, y = _batch()
        with pytest.raises(TypeError, match='AugmentationCallback'):
            MixupAugmentation(n_classes=4)(X.numpy(), y.numpy(), None, None, X.numpy(), y.numpy())

    def test_the_yaml_rejects_it_in_the_split_steps(self):
        issues = IssueCollector()
        PreprocessingYamlLoader.interpret_split([{'MixupAugmentation': {'n_classes': 4}}], issues, 'split')
        assert [(i.code, i.path) for i in issues.issues] == [('invalid_value', 'split[0].MixupAugmentation')]


class _TrainAcc(Callback):
    name = 'train_acc'

    def __init__(self, sink):
        self.sink = sink

    def on_epoch_end(self, epoch, logs):
        self.sink.append(logs['train_acc'])
        return False

    def clone(self):
        return _TrainAcc(self.sink)

    def to_dict(self):
        return {}


class TestTraining:
    def test_trains_with_mixed_labels_and_counts_the_heavier_class(self):
        with cpu_only():
            rng = np.random.default_rng(0)
            X = rng.standard_normal((48, 3, 32)).astype(np.float32)
            y = np.array([0, 1, 2, 3] * 12)
            accs = []
            torch.manual_seed(0)
            model = CNN1DModel(DataSpecs(n_channels=3, n_classes=4, n_times=32, sfreq=32.0),
                               CNN1DHParams(n_filters=4, kernel_size=3, n_layers=1))
            before = copy.deepcopy(model.state_dict())
            config = TrainerConfig(n_epochs=3, batch_size=16, label_smoothing=0.1, callbacks=[
                AugmentationCallback([MixupAugmentation(n_classes=4)]), EarlyStoppingCallback(patience=10),
                _TrainAcc(accs)])
            outcome = Trainer(model, torch.device('cpu'), config).fit(X, y, LabelEncoder().fit(y), X, y)
            assert outcome.epochs_run == 3 and len(accs) == 3 and all(0.0 <= a <= 1.0 for a in accs)
            assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
