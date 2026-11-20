# tests/test_random_crop.py
"""RandomCropAugmentation (training crops, fixed evaluation window) and its use as online augmentation."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.augmentation.random_crop import RandomCropAugmentation
from src.data.data_specs import DataSpecs
from src.preprocessing.base_split_step import SplitSpecs
from src.training.callbacks import AugmentationCallback, EarlyStoppingCallback
from src.utils.torch_utils import cpu_only


def _data(n=12, n_times=100, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3, n_times)).astype(np.float32)
    return X, np.array([0, 1] * (n // 2))


def _is_window_of(crop, trial, starts):
    return any(np.array_equal(crop, trial[:, s:s + crop.shape[1]]) for s in starts)


class TestTransform:
    @pytest.mark.parametrize('as_tensor', [False, True])
    def test_one_window_per_trial_inside_the_range(self, as_tensor):
        X, y = _data()
        aug = RandomCropAugmentation(window_size=40, train_starts=(10, 30))
        torch.manual_seed(0)
        X_crop, y_crop = aug.transform(torch.from_numpy(X) if as_tensor else X, y)
        X_crop = X_crop.numpy() if as_tensor else X_crop
        assert X_crop.shape == (12, 3, 40) and np.array_equal(y_crop, y)
        assert all(_is_window_of(X_crop[i], X[i], range(10, 31)) for i in range(12))

    def test_same_seed_same_crops_and_numpy_matches_torch(self):
        X, y = _data()
        aug = RandomCropAugmentation(window_size=40)
        torch.manual_seed(3)
        a = aug.transform(X, y)[0]
        torch.manual_seed(3)
        b = aug.transform(torch.from_numpy(X), y)[0].numpy()
        assert np.array_equal(a, b)
        torch.manual_seed(4)
        assert not np.array_equal(a, aug.transform(X, y)[0])     # new draws, new crops

    @pytest.mark.parametrize('as_tensor', [False, True])
    def test_one_start_for_the_whole_batch(self, as_tensor):
        X, y = _data(n=12)
        torch.manual_seed(0)
        X_crop, _ = RandomCropAugmentation(window_size=40, same_start_per_batch=True).transform(
            torch.from_numpy(X) if as_tensor else X, y)
        X_crop = np.asarray(X_crop)
        start = next(s for s in range(61) if np.array_equal(X_crop[0], X[0][:, s:s + 40]))
        assert all(np.array_equal(X_crop[i], X[i][:, start:start + 40]) for i in range(12))
        with pytest.raises(ValueError, match='only declares the window_size'):
            RandomCropAugmentation(window_size=40, same_start_per_batch=True)(X, y, None, None, X, y)

    def test_default_range_is_every_start_that_fits(self):
        X, y = _data(n=200, n_times=50)
        torch.manual_seed(0)
        X_crop = RandomCropAugmentation(window_size=45).transform(X, y)[0]
        assert all(_is_window_of(X_crop[i], X[i], range(0, 6)) for i in range(200))


class TestSplitStep:
    def test_every_split_stays_whole_and_the_network_input_is_the_window(self):
        X, y = _data()
        aug = RandomCropAugmentation(window_size=40)
        X_tr, y_tr, X_v, _, X_te, _ = aug(X, y, X.copy(), y, X.copy(), y)
        assert np.array_equal(X_tr, X) and np.array_equal(y_tr, y) and np.array_equal(X_v, X) and np.array_equal(X_te, X)
        specs = DataSpecs(n_channels=3, n_classes=2, n_times=100, sfreq=100.0)
        assert aug.output_specs(specs).n_times == 40
        assert aug.output_split_specs(SplitSpecs(specs, specs, specs)) == SplitSpecs(specs, specs, specs)

    def test_as_a_split_step_the_starts_are_rejected(self):
        X, y = _data()
        specs = DataSpecs(n_channels=3, n_classes=2, n_times=100, sfreq=100.0)
        for aug in (RandomCropAugmentation(window_size=40, eval_start=50), RandomCropAugmentation(window_size=40, train_starts=(0, 60))):
            with pytest.raises(ValueError, match='only declares the window_size'):
                aug(X, y, None, None, X, y)
            with pytest.raises(ValueError, match='only declares the window_size'):
                aug.output_specs(specs)
            with pytest.raises(ValueError, match='only declares the window_size'):
                aug.output_split_specs(SplitSpecs(specs, specs, specs))

    def test_the_evaluation_window_is_centred_without_eval_start(self):
        X, _ = _data()
        assert np.array_equal(RandomCropAugmentation(window_size=41).eval_view(X), X[:, :, 29:70])
        assert np.array_equal(RandomCropAugmentation(window_size=40, eval_start=50).eval_view(X), X[:, :, 50:90])

    @pytest.mark.parametrize('kwargs, message', [
        ({'window_size': 0}, 'window_size'),
        ({'window_size': 10, 'train_starts': (5, 2)}, 'train_starts'),
        ({'window_size': 10, 'eval_start': -1}, 'eval_start'),
    ])
    def test_invalid(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            RandomCropAugmentation(**kwargs)

    def test_windows_outside_the_trial(self):
        X, y = _data()
        with pytest.raises(ValueError, match='inside'):
            RandomCropAugmentation(window_size=101).output_specs(DataSpecs(n_channels=3, n_classes=2, n_times=100, sfreq=100.0))
        with pytest.raises(ValueError, match='inside'):
            RandomCropAugmentation(window_size=40, train_starts=(0, 70)).transform(X, y)
        with pytest.raises(ValueError, match='inside'):
            RandomCropAugmentation(window_size=40, eval_start=61).eval_view(X)


class TestCallback:
    def test_applies_every_augmentation_and_keeps_the_batch_size(self):
        X = torch.randn(8, 3, 100)
        cb = AugmentationCallback([RandomCropAugmentation(window_size=60), RandomCropAugmentation(window_size=40)])
        X_out, y_out = cb.on_batch_start(X, torch.zeros(8))
        assert X_out.shape == (8, 3, 40) and len(y_out) == 8
        assert cb.clone().to_dict() == cb.to_dict() == {'augmentations': [
            {'augmentation': 'RandomCropAugmentation', 'window_size': 60, 'train_starts': None, 'eval_start': None,
             'same_start_per_batch': False},
            {'augmentation': 'RandomCropAugmentation', 'window_size': 40, 'train_starts': None, 'eval_start': None,
             'same_start_per_batch': False}],
            'repeats': 1}
        assert AugmentationCallback(**cb.to_dict()).to_dict() == cb.to_dict()

    def test_an_augmentation_that_changes_the_batch_size_is_rejected(self):
        from src.augmentation.sliding_window import SlidingWindowAugmentation
        with pytest.raises(ValueError, match='batch size'):
            AugmentationCallback([SlidingWindowAugmentation(window_size=40, window_stride=10)]).on_batch_start(
                np.zeros((4, 3, 100), dtype=np.float32), np.zeros(4))


class TestTraining:
    """A network built for 40 samples trained on 100-sample trials through the callback."""

    @staticmethod
    def _wrapper(callbacks):
        from src.models.fragment import LayerBlock
        from src.models.fragment.blocks.ops.shape import Reduce
        from src.models.fragment.fragment_model import FragmentHParams, FragmentModel
        from src.models.wrappers.nn_wrapper import NNWrapper
        from src.training.procedures import SingleRun
        from src.training.trainer_config import TrainerConfig
        specs = DataSpecs(n_channels=3, n_classes=2, n_times=40, sfreq=100.0)
        model = FragmentModel(specs=specs, hparams=FragmentHParams(), blocks=[
            LayerBlock(nn.Conv1d, out_channels=4, kernel_size=5), Reduce(dim=-1, mode='mean'), LayerBlock(nn.Linear, out_features=2)])
        return NNWrapper(model, SingleRun(TrainerConfig(n_epochs=3, batch_size=4, callbacks=callbacks)), device='cpu')

    def test_trains_on_crops_and_evaluates_on_the_fixed_window(self):
        X, y = _data()
        crop = RandomCropAugmentation(window_size=40, train_starts=(0, 60), eval_start=50)
        X_tr, y_tr, X_v, y_v, X_te, y_te = X, y, X[:4].copy(), y[:4], X[4:].copy(), y[4:]
        seen = []
        with cpu_only():
            wrapper = self._wrapper([AugmentationCallback([crop]), EarlyStoppingCallback(patience=10)])
            wrapper.model.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
            wrapper.fit(X_tr, y_tr, X_val=X_v, y_val=y_v)
            assert len(wrapper.predict(X_te)) == len(y_te)
            assert torch.equal(seen[-1], torch.from_numpy(X_te[:, :, 50:90]))          # the test trials, on the window
            assert np.array_equal(wrapper.extract_features(X_te), wrapper.model.extract_features(X_te[:, :, 50:90]))
        assert {tuple(x.shape[1:]) for x in seen} == {(3, 40)}

    def test_a_network_with_another_input_layout_is_trained_on_cropped_trials(self):
        from src.models.eegnet_model import EEGNetHParams, EEGNetModel
        from src.models.wrappers.nn_wrapper import NNWrapper
        from src.training.callbacks import Callback
        from src.training.procedures import SingleRun
        from src.training.trainer_config import TrainerConfig

        class _Seen(Callback):
            name = 'seen'
            def __init__(self, sink): self.sink = sink
            def on_batch_start(self, X, y): self.sink.append(tuple(X.shape[1:])); return X, y
            def clone(self): return self
            def to_dict(self): return {}

        X, y = _data()
        batches, inputs = [], []
        crop = RandomCropAugmentation(window_size=64, eval_start=20)
        with cpu_only():
            model = EEGNetModel(DataSpecs(n_channels=3, n_classes=2, n_times=64, sfreq=100.0), EEGNetHParams())
            model.register_forward_pre_hook(lambda m, args: inputs.append(tuple(args[0].shape[1:])))
            wrapper = NNWrapper(model, SingleRun(TrainerConfig(n_epochs=2, batch_size=4, callbacks=[
                _Seen(batches), AugmentationCallback([crop])])), device='cpu')
            wrapper.fit(X, y, X_val=X[:4].copy(), y_val=y[:4])
            wrapper.predict(X)
        assert set(batches) == {(3, 100)}                       # the batch callbacks see trials
        assert set(inputs) == {(1, 3, 64)}                      # the network its input layout, cut

    def test_same_seed_same_training(self):
        from src.utils.setup_seed import set_global_seed
        X, y = _data()
        crop = RandomCropAugmentation(window_size=40)
        states = []
        for _ in range(2):
            set_global_seed(7, seed_cuda=False)
            with cpu_only():
                wrapper = self._wrapper([AugmentationCallback([crop])])
                wrapper.fit(X, y)
            states.append(wrapper.model.state_dict())
        assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
