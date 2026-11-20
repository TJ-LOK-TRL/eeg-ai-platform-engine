# tests/test_random_erasing.py
"""RandomErasingAugmentation, AugmentationCallback's repeats, and IFNet trained with both (crop + erase, 5 copies)."""
import numpy as np
import pytest
import torch
from sklearn.preprocessing import LabelEncoder

from src.augmentation.random_crop import RandomCropAugmentation
from src.augmentation.random_erasing import RandomErasingAugmentation
from src.data.data_specs import DataSpecs
from src.preprocessing.yaml.loader import PreprocessingYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector
from src.training.callbacks import AugmentationCallback
from src.training.procedures import SingleRun
from src.training.trainer_config import TrainerConfig
from src.utils.torch_utils import cpu_only

AutoDiscoveryRegistry.discover()


def _batch(n=16, n_times=90, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, n_times, generator=g) + 10.0, torch.randint(0, 4, (n,), generator=g)   # no zeros


def _segments(X_out):
    """Per trial: (start, width) of its zeroed samples, or None."""
    segments = []
    for trial in X_out:
        zero = (trial == 0)
        assert torch.equal(zero.all(dim=0), zero.any(dim=0))                     # every channel or none
        t = torch.nonzero(zero[0]).flatten()
        if len(t) == 0:
            segments.append(None)
            continue
        assert torch.equal(t, torch.arange(t[0], t[-1] + 1))                    # one contiguous segment
        segments.append((int(t[0]), len(t)))
    return segments


class TestTransform:
    def test_one_zeroed_segment_in_every_channel_the_rest_unchanged(self):
        X, y = _batch(n=64)
        torch.manual_seed(0)
        X_out, y_out = RandomErasingAugmentation().transform(X, y)
        assert torch.equal(y_out, y) and torch.equal(X, _batch(n=64)[0])          # labels kept, input not modified
        for trial, erased, segment in zip(X, X_out, _segments(X_out)):
            kept = erased != 0
            assert torch.equal(erased[kept], trial[kept])
            if segment is not None:
                assert int(0.02 * 90) <= segment[1] <= int(90 / 3)

    def test_the_authors_distribution(self):
        X, y = _batch(n=4000, n_times=300)
        torch.manual_seed(1)
        segments = _segments(RandomErasingAugmentation().transform(X, y)[0])
        widths = np.array([w for s in segments if s is not None for w in [s[1]]])
        assert abs(len(widths) / 4000 - 0.5) < 0.03                                # half the trials
        assert widths.min() == int(0.02 * 300) and widths.max() == int(300 / 3) - 1
        assert abs(widths.mean() - (0.02 + 1 / 3) / 2 * 300 + 0.5) < 2              # int() of a uniform width

        torch.manual_seed(2)
        fixed = RandomErasingAugmentation(probability=1.0, min_fraction=0.1, max_fraction=0.1)
        starts = [s for s, _ in _segments(fixed.transform(X, y)[0])]
        assert min(starts) == 0 and max(starts) == 300 - 30                        # every start where it fits
        assert torch.equal(RandomErasingAugmentation(probability=0.0).transform(X, y)[0], X)

    def test_same_seed_same_erasing(self):
        X, y = _batch()
        outs = []
        for _ in range(2):
            torch.manual_seed(3)
            outs.append(RandomErasingAugmentation().transform(X, y)[0])
        assert torch.equal(*outs)

    def test_rejects_bad_parameters_and_numpy(self):
        for kwargs in ({'probability': 1.5}, {'min_fraction': 0.5, 'max_fraction': 0.2}, {'max_fraction': 1.2}):
            with pytest.raises(ValueError):
                RandomErasingAugmentation(**kwargs)
        X, y = _batch()
        with pytest.raises(TypeError, match='torch tensors'):
            RandomErasingAugmentation().transform(X.numpy(), y.numpy())


class TestOnlineOnly:
    def test_as_a_split_step_it_raises(self):
        X, y = _batch()
        with pytest.raises(TypeError, match='AugmentationCallback'):
            RandomErasingAugmentation()(X.numpy(), y.numpy(), None, None, X.numpy(), y.numpy())

    def test_the_yaml_rejects_it_in_the_split_steps(self):
        issues = IssueCollector()
        PreprocessingYamlLoader.interpret_split([{'RandomErasingAugmentation': {}}], issues, 'split')
        assert [(i.code, i.path) for i in issues.issues] == [('invalid_value', 'split[0].RandomErasingAugmentation')]


class TestRepeats:
    @staticmethod
    def _augmentations():
        return [RandomCropAugmentation(window_size=60), RandomErasingAugmentation()]

    def test_one_repeat_is_the_augmentations_alone(self):
        X, y = _batch()
        torch.manual_seed(4)
        X_out, y_out = AugmentationCallback(self._augmentations()).on_batch_start(X, y)
        torch.manual_seed(4)
        X_ref, y_ref = X, y
        for augmentation in self._augmentations():
            X_ref, y_ref = augmentation.transform(X_ref, y_ref)
        assert torch.equal(X_out, X_ref) and torch.equal(y_out, y_ref)

    def test_copies_in_order_each_with_its_own_draws(self):
        X, y = _batch()
        torch.manual_seed(5)
        X_out, y_out = AugmentationCallback(self._augmentations(), repeats=3).on_batch_start(X, y)
        torch.manual_seed(5)
        copies = []
        for _ in range(3):
            X_c = X
            for augmentation in self._augmentations():
                X_c, _ = augmentation.transform(X_c, y)
            copies.append(X_c)
        assert X_out.shape == (48, 3, 60) and torch.equal(X_out, torch.cat(copies))
        assert torch.equal(y_out, torch.cat([y, y, y]))
        assert not torch.equal(copies[0], copies[1])

    def test_mixed_labels_are_copied_with_their_trials(self):
        from src.augmentation.mixup import MixupAugmentation
        X, y = _batch()
        X_out, y_out = AugmentationCallback([MixupAugmentation(n_classes=4)], repeats=3).on_batch_start(X, y)
        assert X_out.shape == (48, 3, 90) and y_out.shape == (48, 4)
        assert torch.allclose(y_out.sum(dim=1), torch.ones(48))

    def test_parameters_and_description(self):
        for repeats in (0, 2.0, True):
            with pytest.raises(ValueError, match='integer'):
                AugmentationCallback(self._augmentations(), repeats=repeats)
        X, y = _batch()
        with pytest.raises(TypeError, match='torch tensors'):
            AugmentationCallback([RandomCropAugmentation(window_size=60)], repeats=2).on_batch_start(X.numpy(), y.numpy())
        with pytest.raises(ValueError, match='only copy'):
            AugmentationCallback([], repeats=5)
        cb = AugmentationCallback([RandomErasingAugmentation()], repeats=5)
        assert cb.clone().to_dict() == cb.to_dict() == {'augmentations': [
            {'augmentation': 'RandomErasingAugmentation', 'probability': 0.5, 'min_fraction': 0.02,
             'max_fraction': 1 / 3}], 'repeats': 5}
        assert AugmentationCallback(**cb.to_dict()).to_dict() == cb.to_dict()


def test_ifnet_trains_on_five_cropped_and_erased_copies_and_evaluates_on_the_fixed_window():
    from src.models.ifnet_model import IFNetHParams, IFNetModel
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 4, 300)).astype(np.float32)
    y = np.array([0, 1, 2] * 10)
    X_tr, y_tr, X_v, y_v = X[:20], y[:20], X[20:], y[20:]
    sizes = []
    with cpu_only():
        torch.manual_seed(0)
        model = IFNetModel(DataSpecs(n_channels=4, n_classes=3, n_times=250, sfreq=250.0), IFNetHParams(n_features=8))
        model.register_forward_pre_hook(lambda m, args: sizes.append((m.training, tuple(args[0].shape))))
        before = {k: v.clone() for k, v in model.state_dict().items()}
        config = TrainerConfig(n_epochs=2, batch_size=8, callbacks=[
            AugmentationCallback([RandomCropAugmentation(window_size=250, eval_start=20), RandomErasingAugmentation()],
                                 repeats=5)])
        info = SingleRun(config).fit(model, torch.device('cpu'), X_tr, y_tr, X_v, y_v, LabelEncoder().fit(y))
    assert info['epochs'] == 2 and X_v.shape[2] == 300                         # validation arrives whole
    assert [s for training, s in sizes if training] == [(40, 4, 250), (40, 4, 250), (20, 4, 250)] * 2
    assert {s for training, s in sizes if not training} == {(10, 4, 250)}
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
