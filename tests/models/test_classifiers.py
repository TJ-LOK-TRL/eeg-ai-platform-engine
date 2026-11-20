# tests/models/test_classifiers.py
"""
Tests for IClassifier implementations.

All tests use tiny random feature arrays (no EEG data needed).
Pattern: fit on (n_samples, n_features), predict returns string labels.

Classes tested:
  - LDAClassifier
  - SVMClassifier
  - PipelineClassifier (wrapping LDA)
"""

import numpy as np
import pytest

from src.models.classifiers.lda_classifier import LDAClassifier
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier

_rng = np.random.default_rng(1)
_X   = _rng.standard_normal((40, 20)).astype(np.float32)
_Y   = np.array(['left', 'right', 'feet', 'tongue'] * 10)

_X2  = _rng.standard_normal((20, 10)).astype(np.float32)
_Y2  = np.array(['a', 'b'] * 10)


# ── LDAClassifier ─────────────────────────────────────────────────────────────

class TestLDAClassifier:
    def _clf(self, **kwargs):
        return LDAClassifier(**kwargs)

    def test_fit_predict_returns_correct_shape(self):
        clf = self._clf()
        clf.fit(_X, _Y)
        preds = clf.predict(_X)
        assert preds.shape == (40,)

    def test_predictions_are_string_labels(self):
        clf = self._clf()
        clf.fit(_X, _Y)
        preds = clf.predict(_X)
        assert all(isinstance(p, str) for p in preds)

    def test_predictions_within_known_classes(self):
        clf = self._clf()
        clf.fit(_X, _Y)
        known = set(_Y.tolist())
        assert set(clf.predict(_X)).issubset(known)

    def test_clone_returns_same_type(self):
        assert isinstance(self._clf().clone(), LDAClassifier)

    def test_clone_preserves_solver(self):
        cloned = self._clf(solver='lsqr').clone()
        assert cloned.solver == 'lsqr'

    def test_clone_is_unfitted(self):
        clf = self._clf()
        clf.fit(_X, _Y)
        cloned = clf.clone()
        assert cloned._lda is None

    def test_get_hyperparams_has_solver(self):
        hp = self._clf(solver='lsqr').get_hyperparams()
        assert 'solver' in hp
        assert hp['solver'] == 'lsqr'

    def test_name_property_contains_solver(self):
        name = self._clf(solver='lsqr').name
        assert 'lsqr' in name

    def test_binary_classification(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        preds = clf.predict(_X2)
        assert set(preds).issubset({'a', 'b'})

    def test_fit_predict_different_subset(self):
        clf   = self._clf()
        X_sub = _X[:20]
        y_sub = _Y[:20]
        clf.fit(X_sub, y_sub)
        preds = clf.predict(_X[:10])
        assert len(preds) == 10


# ── SVMClassifier ─────────────────────────────────────────────────────────────

class TestSVMClassifier:
    def _clf(self, **kwargs):
        return SVMClassifier(**kwargs)

    def test_fit_predict_returns_correct_shape(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        preds = clf.predict(_X2)
        assert preds.shape == (20,)

    def test_predictions_are_string_labels(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        preds = clf.predict(_X2)
        assert all(isinstance(p, str) for p in preds)

    def test_predictions_within_known_classes(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        assert set(clf.predict(_X2)).issubset({'a', 'b'})

    def test_clone_returns_same_type(self):
        assert isinstance(self._clf().clone(), SVMClassifier)

    def test_clone_preserves_hyperparams(self):
        clf    = self._clf(kernel='linear', C=0.5)
        cloned = clf.clone()
        assert cloned.kernel == 'linear'
        assert cloned.C      == pytest.approx(0.5)

    def test_clone_is_unfitted(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        cloned = clf.clone()
        assert cloned._pipeline is None

    def test_get_hyperparams_has_kernel_C_gamma(self):
        hp = self._clf(kernel='linear', C=2.0, gamma='auto').get_hyperparams()
        assert hp['kernel'] == 'linear'
        assert hp['C']      == pytest.approx(2.0)
        assert hp['gamma']  == 'auto'

    def test_name_property_contains_kernel(self):
        assert 'linear' in self._clf(kernel='linear').name

    def test_different_kernels_accepted(self):
        for kernel in ('linear', 'rbf', 'poly'):
            clf = self._clf(kernel=kernel)
            clf.fit(_X2, _Y2)
            assert len(clf.predict(_X2)) == 20


# ── PipelineClassifier ────────────────────────────────────────────────────────

class TestPipelineClassifier:
    def _clf(self, **kwargs):
        return PipelineClassifier(classifier=LDAClassifier(), **kwargs)

    def test_fit_predict_returns_correct_shape(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        preds = clf.predict(_X2)
        assert preds.shape == (20,)

    def test_predictions_are_string_labels(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        assert all(isinstance(p, str) for p in clf.predict(_X2))

    def test_predictions_within_known_classes(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        assert set(clf.predict(_X2)).issubset({'a', 'b'})

    def test_clone_returns_same_type(self):
        assert isinstance(self._clf().clone(), PipelineClassifier)

    def test_clone_is_unfitted(self):
        clf = self._clf()
        clf.fit(_X2, _Y2)
        cloned = clf.clone()
        assert cloned._pipeline is None

    def test_name_contains_inner_classifier(self):
        name = self._clf().name
        assert 'Pipeline' in name

    def test_get_hyperparams_has_classifier_key(self):
        hp = self._clf().get_hyperparams()
        assert 'classifier' in hp

    def test_wrapping_svm(self):
        clf = PipelineClassifier(classifier=SVMClassifier(kernel='linear'))
        clf.fit(_X2, _Y2)
        preds = clf.predict(_X2)
        assert set(preds).issubset({'a', 'b'})


class TestExtraTreeClassifier:
    def test_same_predictions_as_sklearn_with_the_same_seed(self):
        from sklearn.tree import ExtraTreeClassifier as SKExtraTreeClassifier
        from src.models.classifiers.extra_tree_classifier import ExtraTreeClassifier
        clf = ExtraTreeClassifier(random_state=7)
        clf.fit(_X, _Y)
        ref = SKExtraTreeClassifier(random_state=7).fit(_X, _Y)
        np.testing.assert_array_equal(clf.predict(_X2.repeat(2, axis=1)), ref.predict(_X2.repeat(2, axis=1)))

    def test_the_seed_picks_the_tree(self):
        from src.models.classifiers.extra_tree_classifier import ExtraTreeClassifier
        a, b = ExtraTreeClassifier(random_state=0), ExtraTreeClassifier(random_state=1)
        a.fit(_X, _Y)
        b.fit(_X, _Y)
        assert not np.array_equal(a.predict_proba(_X2.repeat(2, axis=1)), b.predict_proba(_X2.repeat(2, axis=1)))
        assert a.clone().random_state == 0
        assert ExtraTreeClassifier(max_depth=3, random_state=5).clone().max_depth == 3

    def test_random_state_is_searchable(self):
        from src.models.classifiers.extra_tree_classifier import ExtraTreeClassifier
        clf = PipelineClassifier(classifier=ExtraTreeClassifier(), param_grid={'clf__random_state': [0, 1, 2]}, cv=2, n_jobs=1)
        clf.fit(_X, _Y)
        assert clf._pipeline.best_params_['clf__random_state'] in (0, 1, 2)
