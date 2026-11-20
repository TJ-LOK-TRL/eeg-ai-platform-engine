# tests/models/test_nn_models.py
"""
Forward-pass tests for BaseNN subclasses.

No training is performed — all tests use model.eval() with dummy tensors.
Parametrized over four architectures: EEGNet, ShallowConvNet, CNN1D, LSTM.

Shared tiny specs: n_channels=4, n_classes=2, n_times=128, sfreq=128.0
All models accept numpy input via extract_features() / input_adapter.transform().
"""

import numpy as np
import pytest
import torch

from src.data.data_specs import DataSpecs
from src.models.cnn1d_model import CNN1DModel, CNN1DHParams
from src.models.eegnet_model import EEGNetModel, EEGNetHParams
from src.models.lstm_model import LSTMModel, LSTMHParams
from src.models.shallow_convnet import ShallowConvNet, ShallowConvNetHParams
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.callbacks import CheckpointCallback
from src.training.trainer_config import TrainerConfig

_TINY = DataSpecs(n_channels=4, n_classes=2, n_times=128, sfreq=128.0)
_rng  = np.random.default_rng(2)
_X    = _rng.standard_normal((8, 4, 128)).astype(np.float32)

_NN_PARAMS = [
    pytest.param(
        EEGNetModel,
        EEGNetHParams(kern_length=32, pool1=4, pool2=8),
        id='EEGNet',
    ),
    pytest.param(
        ShallowConvNet,
        ShallowConvNetHParams(pool_kernel_size=20, pool_stride=5),
        id='ShallowConvNet',
    ),
    pytest.param(
        CNN1DModel,
        CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1),
        id='CNN1D',
    ),
    pytest.param(
        LSTMModel,
        LSTMHParams(hidden_size=16, num_layers=1),
        id='LSTM',
    ),
]


# ── parametrized forward / feature tests ─────────────────────────────────────

class TestNNModelsForward:
    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_forward_output_shape(self, cls, hparams):
        model = cls(_TINY, hparams)
        model.eval()
        with torch.no_grad():
            x = model.input_adapter.transform(_X)
            out = model.forward(x)
        assert out.shape == (8, 2)

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_forward_output_is_tensor(self, cls, hparams):
        model = cls(_TINY, hparams)
        model.eval()
        with torch.no_grad():
            x   = model.input_adapter.transform(_X)
            out = model.forward(x)
        assert isinstance(out, torch.Tensor)

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_extract_features_shape(self, cls, hparams):
        model = cls(_TINY, hparams)
        feat  = model.extract_features(_X)
        assert feat.ndim == 2
        assert feat.shape[0] == 8

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_extract_features_returns_numpy(self, cls, hparams):
        model = cls(_TINY, hparams)
        feat  = model.extract_features(_X)
        assert isinstance(feat, np.ndarray)

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_clone_returns_same_type(self, cls, hparams):
        model  = cls(_TINY, hparams)
        cloned = model.clone()
        assert type(cloned) is type(model)

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_clone_is_different_object(self, cls, hparams):
        model = cls(_TINY, hparams)
        assert model.clone() is not model

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_clone_produces_same_output_shape(self, cls, hparams):
        model  = cls(_TINY, hparams)
        cloned = model.clone()
        assert model.extract_features(_X).shape == cloned.extract_features(_X).shape

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_get_hyperparams_returns_dict(self, cls, hparams):
        model = cls(_TINY, hparams)
        hp    = model.get_hyperparams()
        assert isinstance(hp, dict)
        assert len(hp) > 0

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_get_specs_matches_construction(self, cls, hparams):
        model = cls(_TINY, hparams)
        specs = model.get_specs()
        assert specs['n_channels'] == 4
        assert specs['n_classes']  == 2
        assert specs['n_times']    == 128

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_from_specs_and_hparams_roundtrip(self, cls, hparams):
        model  = cls(_TINY, hparams)
        model2 = cls.from_specs_and_hparams(model.get_specs(), model.get_hyperparams())
        assert type(model2) is type(model)
        assert model2.extract_features(_X).shape == model.extract_features(_X).shape

    @pytest.mark.parametrize('cls,hparams', _NN_PARAMS)
    def test_name_contains_class_name(self, cls, hparams):
        model = cls(_TINY, hparams)
        assert cls.__name__ in model.name


# ── EEGNet-specific ───────────────────────────────────────────────────────────

class TestEEGNetSpecific:
    def _model(self, **kwargs):
        return EEGNetModel(_TINY, EEGNetHParams(kern_length=32, **kwargs))

    def test_custom_F1_D(self):
        model = self._model(F1=4, D=2, pool1=4, pool2=8)
        feat  = model.extract_features(_X)
        assert feat.ndim == 2

    def test_forward_no_gradient_accumulation(self):
        model = self._model(pool1=4, pool2=8)
        model.eval()
        with torch.no_grad():
            x   = model.input_adapter.transform(_X)
            out = model(x)
        assert not out.requires_grad

    def test_hparams_preserved_in_clone(self):
        model  = EEGNetModel(_TINY, EEGNetHParams(kern_length=32, F1=4, D=2, pool1=4, pool2=8))
        cloned = model.clone()
        assert cloned.hparams.F1 == 4
        assert cloned.hparams.D  == 2


# ── ShallowConvNet-specific ───────────────────────────────────────────────────

class TestShallowConvNetSpecific:
    def test_hparams_preserved_in_clone(self):
        hp     = ShallowConvNetHParams(n_temporal_filters=20, pool_kernel_size=20, pool_stride=5)
        model  = ShallowConvNet(_TINY, hp)
        cloned = model.clone()
        assert cloned.hparams.n_temporal_filters == 20

    def test_different_pool_strides_work(self):
        for stride in (3, 5, 10):
            hp    = ShallowConvNetHParams(pool_kernel_size=20, pool_stride=stride)
            model = ShallowConvNet(_TINY, hp)
            feat  = model.extract_features(_X)
            assert feat.ndim == 2


# ── CNN1D-specific ────────────────────────────────────────────────────────────

class TestCNN1DSpecific:
    def test_hparams_preserved_in_clone(self):
        hp     = CNN1DHParams(n_filters=16, kernel_size=5, n_layers=2)
        model  = CNN1DModel(_TINY, hp)
        cloned = model.clone()
        assert cloned.hparams.n_filters  == 16
        assert cloned.hparams.n_layers   == 2

    def test_input_adapter_produces_3d_tensor(self):
        model = CNN1DModel(_TINY, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1))
        x     = model.input_adapter.transform(_X)
        assert x.ndim == 3  # (batch, channels, times)


# ── LSTM-specific ─────────────────────────────────────────────────────────────

class TestLSTMSpecific:
    def test_hparams_preserved_in_clone(self):
        hp     = LSTMHParams(hidden_size=32, num_layers=2)
        model  = LSTMModel(_TINY, hp)
        cloned = model.clone()
        assert cloned.hparams.hidden_size == 32
        assert cloned.hparams.num_layers  == 2

    def test_input_adapter_produces_sequence_format(self):
        model = LSTMModel(_TINY, LSTMHParams(hidden_size=16, num_layers=1))
        x     = model.input_adapter.transform(_X)
        # LSTMAdapter: (batch, channels, times) → (batch, times, channels)
        assert x.shape == (8, 128, 4)


# ── checkpoint save/resume, configured directly in Python (no YAML) ──────────
#
# Exercises Trainer/CheckpointCallback in isolation, the same mechanism that
# src.evaluation.evaluators.execution._configure_checkpointing wires up
# automatically for benchmark runs (see tests/benchmark/test_checkpoint_integration.py
# for that end-to-end path). Uses CNN1D, the smallest architecture, and a
# handful of epochs on the tiny shared _X so it stays fast.

class TestCheckpointResume:
    def _make_model(self):
        return CNN1DModel(_TINY, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1))

    def test_checkpoint_file_created_every_n_epochs(self, tmp_path):
        cfg = TrainerConfig(
            n_epochs=4,
            batch_size=4,
            callbacks=[CheckpointCallback(checkpoint_dir=str(tmp_path), every_n_epochs=2)],
        )
        wrapper = NNWrapper(nn_model=self._make_model(), training=SingleRun(cfg), device='cpu')
        wrapper.set_run_id('save-test')
        y = _rng.integers(0, 2, size=8)
        wrapper.fit(_X, y)

        ckpt_path = tmp_path / 'checkpoint_save-test.pt'
        assert ckpt_path.exists()
        ckpt = torch.load(ckpt_path, map_location='cpu')
        # every_n_epochs=2, n_epochs=4 -> last save at 0-indexed epoch 3.
        assert ckpt['epoch'] == 3

    def test_no_checkpoint_dir_writes_nothing(self, tmp_path):
        cfg = TrainerConfig(n_epochs=2, batch_size=4, callbacks=[])
        wrapper = NNWrapper(nn_model=self._make_model(), training=SingleRun(cfg), device='cpu')
        y = _rng.integers(0, 2, size=8)
        wrapper.fit(_X, y)
        assert list(tmp_path.iterdir()) == []

    def test_resume_skips_already_trained_epochs(self, tmp_path, capsys):
        y = _rng.integers(0, 2, size=8)

        cfg1 = TrainerConfig(
            n_epochs=2,
            batch_size=4,
            callbacks=[CheckpointCallback(checkpoint_dir=str(tmp_path), every_n_epochs=1)],
        )
        wrapper1 = NNWrapper(nn_model=self._make_model(), training=SingleRun(cfg1), device='cpu')
        wrapper1.set_run_id('resume-test')
        wrapper1.fit(_X, y)

        # Fresh model/trainer instances with the same run_id, simulating a
        # brand new process picking up after the previous one was killed.
        cfg2 = TrainerConfig(
            n_epochs=4,
            batch_size=4,
            callbacks=[CheckpointCallback(checkpoint_dir=str(tmp_path), every_n_epochs=1)],
        )
        wrapper2 = NNWrapper(nn_model=self._make_model(), training=SingleRun(cfg2), device='cpu')
        wrapper2.set_run_id('resume-test')

        capsys.readouterr()
        wrapper2.fit(_X, y)
        out = capsys.readouterr().out

        assert 'Resuming from checkpoint' in out
        assert 'Resumed from epoch 2' in out

        ckpt = torch.load(tmp_path / 'checkpoint_resume-test.pt', map_location='cpu')
        # n_epochs=4, every_n_epochs=1 -> last save at 0-indexed epoch 3.
        assert ckpt['epoch'] == 3
