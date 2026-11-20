# tests/models/test_wrappers.py
"""
Tests for model wrappers: EncoderClassifierWrapper, NNWrapper, LazyModel.

EncoderClassifierWrapper — fast: uses HjorthEncoder (no fit) + LDAClassifier.
NNWrapper — minimal: 1-epoch training on tiny dummy data with CNN1DModel.
LazyModel — factory pattern: defers construction until instantiate(specs) is called.
"""

import numpy as np
import torch
import pytest

from src.data.data_specs import DataSpecs
from src.models.classifiers.lda_classifier import LDAClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.cnn1d_model import CNN1DModel, CNN1DHParams
from src.models.core.base_hparams import BaseHParams
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.encoders.identity_encoder import IdentityEncoder
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.models.wrappers.lazy_model import LazyModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.trainer_config import TrainerConfig

# ── shared data ────────────────────────────────────────────────────────────────

_SPECS = DataSpecs(n_channels=8, n_classes=2, n_times=256, sfreq=256.0)
_rng   = np.random.default_rng(3)
_X     = _rng.standard_normal((20, 8, 256)).astype(np.float32)
_Y     = np.array(['left', 'right'] * 10)

# Tiny specs for NNWrapper (1 epoch, 1 batch → sub-second)
_TINY  = DataSpecs(n_channels=4, n_classes=2, n_times=64, sfreq=128.0)
_X_T   = _rng.standard_normal((12, 4, 64)).astype(np.float32)
_Y_T   = np.array(['a', 'b'] * 6)
_CFG   = TrainerConfig(n_epochs=1, batch_size=12, callbacks=[])


def _make_ecw():
    return EncoderClassifierWrapper(
        encoder=HjorthEncoder(_SPECS, HjorthHParams()),
        classifier=LDAClassifier(),
    )


def _make_nn_wrapper():
    model = CNN1DModel(_TINY, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1))
    return NNWrapper(model, SingleRun(_CFG))


def _make_lazy():
    def _factory(specs: DataSpecs):
        enc = IdentityEncoder(specs, BaseHParams())
        clf = LDAClassifier()
        return EncoderClassifierWrapper(enc, clf)
    return LazyModel(model_name='TestLazy', factory=_factory)


# ── EncoderClassifierWrapper ──────────────────────────────────────────────────

class TestEncoderClassifierWrapper:
    def test_predict_before_fit_raises(self):
        ecw = _make_ecw()
        with pytest.raises(RuntimeError):
            ecw.predict(_X)

    def test_is_fitted_false_before_fit(self):
        assert _make_ecw().is_fitted is False

    def test_fit_sets_is_fitted(self):
        ecw = _make_ecw()
        ecw.fit(_X, _Y)
        assert ecw.is_fitted is True

    def test_predict_returns_correct_shape(self):
        ecw = _make_ecw()
        ecw.fit(_X, _Y)
        preds = ecw.predict(_X)
        assert preds.shape == (20,)

    def test_predict_labels_are_strings(self):
        ecw = _make_ecw()
        ecw.fit(_X, _Y)
        assert all(isinstance(p, str) for p in ecw.predict(_X))

    def test_predictions_within_known_classes(self):
        ecw = _make_ecw()
        ecw.fit(_X, _Y)
        assert set(ecw.predict(_X)).issubset({'left', 'right'})

    def test_clone_returns_same_type(self):
        assert isinstance(_make_ecw().clone(), EncoderClassifierWrapper)

    def test_clone_creates_unfitted_copy(self):
        ecw = _make_ecw()
        ecw.fit(_X, _Y)
        cloned = ecw.clone()
        assert isinstance(cloned, EncoderClassifierWrapper)
        assert cloned.is_fitted is False

    def test_name_concatenates_encoder_and_classifier(self):
        name = _make_ecw().name
        assert 'HjorthEncoder' in name
        assert 'LDAClassifier' in name

    def test_get_hyperparams_has_encoder_and_classifier_keys(self):
        hp = _make_ecw().get_hyperparams()
        assert 'encoder'    in hp
        assert 'classifier' in hp

    def test_get_specs_delegates_to_encoder(self):
        specs = _make_ecw().get_specs()
        assert specs['n_channels'] == 8

    def test_with_svm_classifier(self):
        ecw = EncoderClassifierWrapper(
            encoder=HjorthEncoder(_SPECS, HjorthHParams()),
            classifier=SVMClassifier(kernel='linear'),
        )
        ecw.fit(_X, _Y)
        preds = ecw.predict(_X)
        assert set(preds).issubset({'left', 'right'})

    def test_save_load_roundtrip(self, tmp_path):
        ecw = _make_ecw()
        ecw.fit(_X, _Y)
        preds_before = ecw.predict(_X)

        path = str(tmp_path / 'ecw.joblib')
        ecw.save(path)

        loaded = EncoderClassifierWrapper.load(path)
        preds_after = loaded.predict(_X)

        assert loaded.is_fitted is True
        assert np.array_equal(preds_before, preds_after)

    def test_save_requires_fit(self, tmp_path):
        ecw = _make_ecw()
        path = str(tmp_path / 'ecw.joblib')
        ecw.save(path)
        loaded = EncoderClassifierWrapper.load(path)
        assert loaded.is_fitted is False


# ── NNWrapper ─────────────────────────────────────────────────────────────────

class TestNNWrapper:
    def test_predict_before_fit_raises(self):
        wrapper = _make_nn_wrapper()
        with pytest.raises(RuntimeError):
            wrapper.predict(_X_T)

    def test_is_fitted_false_before_fit(self):
        assert _make_nn_wrapper().is_fitted is False

    def test_fit_sets_is_fitted(self):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)
        assert wrapper.is_fitted is True

    def test_predict_returns_correct_shape(self):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)
        preds = wrapper.predict(_X_T)
        assert preds.shape == (12,)

    def test_predict_labels_are_strings(self):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)
        preds = wrapper.predict(_X_T)
        assert all(isinstance(p, str) for p in preds)

    def test_predictions_within_known_classes(self):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)
        assert set(wrapper.predict(_X_T)).issubset({'a', 'b'})

    def test_clone_returns_same_type(self):
        assert isinstance(_make_nn_wrapper().clone(), NNWrapper)

    def test_clone_creates_unfitted_copy(self):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)
        cloned  = wrapper.clone()
        assert isinstance(cloned, NNWrapper)
        assert cloned.is_fitted is False

    def test_name_contains_arch_name(self):
        assert 'CNN1DModel' in _make_nn_wrapper().name

    def test_get_hyperparams_returns_dict(self):
        hp = _make_nn_wrapper().get_hyperparams()
        assert isinstance(hp, dict)

    def test_get_specs_matches_construction(self):
        specs = _make_nn_wrapper().get_specs()
        assert specs['n_channels'] == 4
        assert specs['n_classes']  == 2

    def test_fingerprint_returns_string(self):
        assert isinstance(_make_nn_wrapper().fingerprint(), str)

    def test_save_load_roundtrip(self, tmp_path):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)
        preds_before = wrapper.predict(_X_T)

        path = str(tmp_path / 'nn_wrapper.pt')
        wrapper.save(path)

        loaded = NNWrapper.load(path)
        preds_after = loaded.predict(_X_T)

        assert loaded.is_fitted is True
        assert np.array_equal(preds_before, preds_after)

    def test_save_load_preserves_label_encoder(self, tmp_path):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)

        path = str(tmp_path / 'nn_wrapper.pt')
        wrapper.save(path)
        loaded = NNWrapper.load(path)

        assert set(loaded._label_encoder.classes_) == {'a', 'b'}

    def test_save_load_config_roundtrip(self, tmp_path):
        wrapper = _make_nn_wrapper()
        wrapper.fit(_X_T, _Y_T)

        path = str(tmp_path / 'nn_wrapper.pt')
        wrapper.save(path)
        loaded = NNWrapper.load(path)

        assert loaded.training.config.n_epochs == _CFG.n_epochs
        assert loaded.training.config.batch_size == _CFG.batch_size


# ── LazyModel ─────────────────────────────────────────────────────────────────

class TestLazyModel:
    def test_name_property(self):
        assert _make_lazy().name == 'TestLazy'

    def test_inner_before_instantiate_raises(self):
        with pytest.raises(RuntimeError, match='instantiate'):
            _ = _make_lazy().inner

    def test_fit_before_instantiate_raises(self):
        lazy = _make_lazy()
        with pytest.raises(RuntimeError):
            lazy.fit(_X, _Y)

    def test_predict_before_instantiate_raises(self):
        lazy = _make_lazy()
        lazy.instantiate(_SPECS)
        lazy.inner.fit(_X, _Y)
        cloned = lazy.clone()
        cloned._inner = None  # forcibly reset
        with pytest.raises(RuntimeError):
            cloned.predict(_X)

    def test_instantiate_then_fit_predict(self):
        lazy = _make_lazy()
        lazy.instantiate(_SPECS)
        lazy.fit(_X, _Y)
        preds = lazy.predict(_X)
        assert preds.shape == (20,)
        assert set(preds).issubset({'left', 'right'})

    def test_fingerprint_before_instantiate_is_string(self):
        fp = _make_lazy().fingerprint()
        assert isinstance(fp, str)
        assert 'TestLazy' in fp

    def test_fingerprint_after_instantiate_is_string(self):
        lazy = _make_lazy()
        lazy.instantiate(_SPECS)
        fp = lazy.fingerprint()
        assert isinstance(fp, str)

    def test_clone_preserves_model_name(self):
        lazy   = _make_lazy()
        cloned = lazy.clone()
        assert cloned.name == 'TestLazy'

    def test_clone_before_instantiate_creates_pending_clone(self):
        lazy   = _make_lazy()
        cloned = lazy.clone()
        assert cloned._inner is None

    def test_clone_after_instantiate_also_instantiates(self):
        lazy = _make_lazy()
        lazy.instantiate(_SPECS)
        cloned = lazy.clone()
        assert cloned._inner is not None

    def test_repr_shows_pending_before_instantiate(self):
        assert 'pending' in repr(_make_lazy())

    def test_repr_shows_instantiated_after_instantiate(self):
        lazy = _make_lazy()
        lazy.instantiate(_SPECS)
        assert 'instantiated' in repr(lazy)


def test_nn_wrapper_predicts_only_classes_seen_in_fit():
    # dataset with 3 classes, subject with 2: the network has 3 outputs, the label encoder 2
    model = CNN1DModel(DataSpecs(n_channels=4, n_classes=3, n_times=64, sfreq=128.0),
                       CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1))
    wrapper = NNWrapper(model, SingleRun(_CFG))
    wrapper.fit(_X_T, _Y_T)
    head = [m for m in wrapper.model.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        head.bias[2] = 1e6          # make the never-trained third output the largest
    pred = wrapper.predict(_X_T)
    assert set(pred) <= {'a', 'b'}
