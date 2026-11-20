# tests/models/test_selectors.py
"""
Tests for MRMRSelector (src/models/selectors/mrmr_selector.py).

Fast (pure numpy/pandas):
  - fit/transform shape and sklearn-pipeline compatibility
  - the vectorized relevance/redundancy callables select the exact same
    features, in the same order, as the mrmr package's own defaults
    (regression test against library drift - see the speed comparison
    that motivated this in git history)
"""

import numpy as np
import pandas as pd
import pytest
from mrmr import mrmr_classif

from src.models.selectors.mrmr_selector import MRMRSelector, _fast_relevance, _fast_redundancy

_rng = np.random.default_rng(0)
_X   = _rng.standard_normal((60, 40)).astype(np.float64)
_Y   = np.array(['left', 'right'] * 30)


class TestMRMRSelector:
    def test_fit_transform_shape(self):
        sel  = MRMRSelector(k=10)
        feat = sel.fit_transform(_X, _Y)
        assert feat.shape == (60, 10)

    def test_selected_indices_are_valid_columns(self):
        sel = MRMRSelector(k=10)
        sel.fit(_X, _Y)
        assert len(sel._selected_indices) == 10
        assert all(0 <= i < _X.shape[1] for i in sel._selected_indices)

    def test_transform_before_fit_returns_empty(self):
        sel = MRMRSelector(k=10)
        # no fit() called - _selected_indices is still empty
        out = sel.transform(_X)
        assert out.shape == (60, 0)

    def test_k_larger_than_n_features_selects_all_available(self):
        sel  = MRMRSelector(k=1000)
        feat = sel.fit_transform(_X, _Y)
        assert feat.shape[1] <= _X.shape[1]

    def test_matches_library_defaults_exactly(self):
        """
        The vectorized relevance/redundancy callables must select the same
        features, in the same order, as mrmr_classif's own 'f'/'c' defaults -
        this is a performance-only change, never a behavior change.
        """
        df, target = pd.DataFrame(_X), pd.Series(_Y)

        fast = mrmr_classif(
            X=df, y=target, K=10,
            relevance=_fast_relevance, redundancy=_fast_redundancy,
            n_jobs=1, show_progress=False,
        )
        default = mrmr_classif(X=df, y=target, K=10, show_progress=False)

        assert fast == default

    def test_sklearn_clone_preserves_k(self):
        from sklearn.base import clone
        sel    = MRMRSelector(k=15)
        cloned = clone(sel)
        assert cloned.k == 15
        assert cloned._selected_indices == []


class TestKBestSelector:
    def test_matches_sklearn_select_kbest(self):
        from sklearn.feature_selection import SelectKBest, f_classif
        from src.models.selectors.kbest_selector import KBestSelector
        ours = KBestSelector(k=10).fit_transform(_X, _Y)
        ref  = SelectKBest(f_classif, k=10).fit_transform(_X, _Y)
        np.testing.assert_array_equal(ours, ref)

    def test_mutual_info_score_func(self):
        from src.models.selectors.kbest_selector import KBestSelector
        assert KBestSelector(k=5, score_func='mutual_info_classif').fit_transform(_X, _Y).shape == (60, 5)

    def test_unknown_score_func_raises(self):
        from src.models.selectors.kbest_selector import KBestSelector
        with pytest.raises(ValueError, match='score_func'):
            KBestSelector(score_func='chi3').fit(_X, _Y)

    def test_chi2_matches_sklearn(self):
        from sklearn.feature_selection import SelectKBest, chi2
        from src.models.selectors.kbest_selector import KBestSelector
        X = np.abs(_X)
        np.testing.assert_array_equal(KBestSelector(k=7, score_func='chi2').fit_transform(X, _Y),
                                      SelectKBest(chi2, k=7).fit_transform(X, _Y))

    def test_single_feature_svm_matches_the_reference_ranking(self):
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.svm import SVC
        from src.models.selectors.kbest_selector import KBestSelector
        X = _X[:, :12]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = [cross_val_score(SVC(kernel='rbf', C=1.0, gamma='scale'), X[:, j:j + 1], _Y, cv=cv, n_jobs=1).mean()
                  for j in range(X.shape[1])]
        ranking = np.argsort(scores)[::-1]
        selector = KBestSelector(k=5, score_func='single_feature_svm').fit(X, _Y)
        np.testing.assert_array_equal(selector.transform(X), X[:, ranking[:5]])
        assert selector.get_support().sum() == 5
        np.testing.assert_array_equal(selector.get_support(indices=True), ranking[:5])

    def test_single_feature_svm_support_follows_the_transform_order(self):
        from src.models.selectors.kbest_selector import KBestSelector
        X = _X[:, :10]
        selector = KBestSelector(k=4, score_func='single_feature_svm').fit(X, _Y)
        np.testing.assert_array_equal(X[:, selector.get_support(indices=True)], selector.transform(X))

    def test_single_feature_svm_seed_is_part_of_the_cache_key(self):
        from src.models.selectors.kbest_selector import single_feature_svm_scores
        X = _X[:, :8] + 0.456
        a, b = single_feature_svm_scores(X, _Y, random_state=1), single_feature_svm_scores(X, _Y, random_state=2)
        assert not np.array_equal(a, b)
        a[:] = -1.0                                 # the caller's copy, not the cache
        assert np.all(single_feature_svm_scores(X, _Y, random_state=1) >= 0)

    def test_negative_k_raises(self):
        from src.models.selectors.kbest_selector import KBestSelector
        with pytest.raises(ValueError, match='non-negative'):
            KBestSelector(k=-1, score_func='single_feature_svm').fit(_X, _Y)

    def test_single_feature_svm_scores_are_reused_for_every_k(self, monkeypatch):
        from src.models.selectors import kbest_selector
        calls = []
        score = kbest_selector.cross_val_score
        monkeypatch.setattr(kbest_selector, 'cross_val_score', lambda *a, **k: calls.append(1) or score(*a, **k))
        X = _X[:, :6] + 0.123          # data no other test scored
        for k in (1, 3, 'all'):
            kbest_selector.KBestSelector(k=k, score_func='single_feature_svm').fit(X, _Y)
        assert len(calls) == 6

    def test_inside_pipeline_classifier(self):
        from src.models.classifiers.pipeline_classifier import PipelineClassifier
        from src.models.classifiers.lda_classifier import LDAClassifier
        from src.models.selectors.kbest_selector import KBestSelector
        from src.models.feature_steps import StandardScaling
        clf = PipelineClassifier(classifier=LDAClassifier(), steps=[StandardScaling(), KBestSelector(k=5)])
        clf.fit(_X, _Y)
        assert set(clf.predict(_X)) <= {'left', 'right'}
        assert clf.clone().steps[1].k == 5

    def test_registered_and_buildable(self):
        from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
        from src.registry.object_builder import ObjectBuilder
        assert 'KBestSelector' in AutoDiscoveryRegistry().list(Category.SELECTOR)
        sel = ObjectBuilder().build({'KBestSelector': {'k': 3, 'score_func': 'f_classif'}})
        assert sel.k == 3
