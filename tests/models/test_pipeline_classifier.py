# tests/models/test_pipeline_classifier.py
"""PipelineClassifier: feature steps, optional grid search, fit_info, identity."""
import numpy as np
import pytest
from sklearn.decomposition import PCA

from src.models.classifiers.lda_classifier import LDAClassifier
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.feature_steps import StandardScaling
from src.models.search_splits import StratifiedFolds, StratifiedHoldout
from src.models.selectors.kbest_selector import KBestSelector

_rng = np.random.default_rng(0)
_X   = _rng.standard_normal((60, 12)) * np.arange(1, 13)
_Y   = np.array(['a', 'b'] * 30)
_X[_Y == 'a', 0] += 3.0


def test_default_steps_standardise_like_before():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    clf = PipelineClassifier(classifier=SVMClassifier(scale=False))
    clf.fit(_X, _Y)
    ref = make_pipeline(StandardScaler(), SVC()).fit(_X, (_Y == 'b').astype(int))
    np.testing.assert_array_equal(clf.predict(_X) == 'b', ref.predict(_X) == 1)
    assert [type(s).__name__ for s in clf.steps] == ['StandardScaling']


def test_search_reports_what_it_chose():
    clf = PipelineClassifier(classifier=SVMClassifier(), steps=[StandardScaling(), KBestSelector()],
                             param_grid={'kbestselector__k': [1, 6], 'clf__C': [0.1, 10]}, n_jobs=1)
    clf.fit(_X, _Y)
    info = clf.fit_info()
    assert set(info['chosen']) == {'kbestselector__k', 'clf__C'} and 0 <= info['inner_score'] <= 1
    assert clf.clone().fit_info() == {}


def test_single_values_fit_once_without_a_search():
    clf = PipelineClassifier(classifier=LDAClassifier(), steps=[KBestSelector()], param_grid={'kbestselector__k': [4]})
    clf.fit(_X, _Y)
    assert clf.fit_info() == {} and clf._pipeline.named_steps['kbestselector'].k == 4
    assert '+grid' not in clf.name


def test_holdout_scores_each_candidate_once(monkeypatch):
    fits = []
    original = SVMClassifier.fit
    monkeypatch.setattr(SVMClassifier, 'fit', lambda self, X, y: fits.append(len(X)) or original(self, X, y))
    clf = PipelineClassifier(classifier=SVMClassifier(), param_grid={'clf__C': [0.1, 1, 10]},
                             cv=StratifiedHoldout(test_size=0.25, seed=0), n_jobs=1)
    clf.fit(_X, _Y)
    assert fits == [45, 45, 45, 60]      # one dev split per candidate, then the refit on all training data


def test_without_refit_the_chosen_candidate_stays_as_fitted_on_the_search_split():
    cv = StratifiedHoldout(test_size=0.25, seed=0)
    clf = PipelineClassifier(classifier=SVMClassifier(), param_grid={'clf__C': [0.01, 10.0]}, cv=cv, n_jobs=1, refit=False)
    clf.fit(_X, _Y)
    train_idx, _ = next(cv.split(_X, _Y))
    ref = PipelineClassifier(classifier=SVMClassifier(C=clf.fit_info()['chosen']['clf__C']), n_jobs=1)
    ref.fit(_X[train_idx], _Y[train_idx])
    np.testing.assert_array_equal(clf.predict(_X), ref.predict(_X))
    assert clf.clone().refit is False and clf.get_hyperparams()['refit'] is False


def test_without_refit_the_search_needs_a_single_split():
    with pytest.raises(ValueError, match='single split'):
        PipelineClassifier(classifier=SVMClassifier(), param_grid={'clf__C': [0.1, 1]}, cv=StratifiedFolds(3), refit=False)


def test_any_sklearn_transformer_is_a_step():
    clf = PipelineClassifier(classifier=LDAClassifier(), steps=[StandardScaling(), PCA(n_components=3)],
                             param_grid={'pca__n_components': [2, 3]}, cv=StratifiedFolds(3), n_jobs=1)
    clf.fit(_X, _Y)
    assert clf.fit_info()['chosen']['pca__n_components'] in (2, 3)


def test_step_names():
    assert PipelineClassifier.step_names([StandardScaling(), KBestSelector(), StandardScaling()]) == \
        ['standardscaling', 'kbestselector', 'standardscaling-2']


@pytest.mark.parametrize('grid, message', [
    ({'select__k': [1, 2]}, 'not a parameter'),
    ({'clf__C': []}, 'non-empty sequence'),
    ({'clf__C': 1.0}, 'non-empty sequence'),
])
def test_invalid_param_grid(grid, message):
    with pytest.raises(ValueError, match=message):
        PipelineClassifier(classifier=SVMClassifier(), steps=[KBestSelector()], param_grid=grid)


def test_identity_includes_every_step_parameter():
    a = PipelineClassifier(classifier=SVMClassifier(), steps=[KBestSelector(k=50)])
    b = PipelineClassifier(classifier=SVMClassifier(), steps=[KBestSelector(k=500)])
    assert a.get_hyperparams() != b.get_hyperparams()
    c = PipelineClassifier(classifier=SVMClassifier(), cv=StratifiedHoldout())
    assert c.get_hyperparams()['cv'] != a.get_hyperparams()['cv']


def test_feature_steps_and_search_splits_are_registered():
    from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
    registry = AutoDiscoveryRegistry()
    registry.discover()
    assert 'StandardScaling' in registry.list(Category.FEATURE_STEP)
    assert {'StratifiedFolds', 'StratifiedHoldout'} <= set(registry.list(Category.SEARCH_SPLIT))


def test_sklearn_clone_and_grid_values_of_any_sequence():
    from sklearn.base import clone
    clf = PipelineClassifier(classifier=SVMClassifier(), steps=[KBestSelector(k=3)], param_grid={'clf__C': range(1, 3)}, n_jobs=1)
    copy = clone(clf)
    assert copy.param_grid == clf.param_grid and copy.steps[0].k == 3 and copy.steps[0] is not clf.steps[0]
    copy.fit(_X, _Y)
    assert copy.fit_info()['chosen']['clf__C'] in (1, 2)
    PipelineClassifier(classifier=SVMClassifier(), param_grid={'clf__C': np.array([0.1, 1.0])})


def test_identity_of_a_function_parameter_is_stable():
    from sklearn.feature_selection import SelectKBest, f_classif
    params = PipelineClassifier(classifier=SVMClassifier(), steps=[SelectKBest(f_classif)]).get_hyperparams()['steps'][0]['params']
    assert params['score_func'] == 'sklearn.feature_selection._univariate_selection.f_classif'


def test_fit_info_through_the_model_wrappers():
    from src.data.data_specs import DataSpecs
    from src.evaluation.evaluators.execution import execute_run
    from src.models.encoders.csp_encoder import CSPEncoder, CSPHParams
    from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
    from src.models.wrappers.lazy_model import LazyModel
    rng = np.random.default_rng(1)
    X, y = rng.standard_normal((40, 4, 64)), np.array(['a', 'b'] * 20)
    specs = DataSpecs(n_channels=4, n_classes=2, n_times=64, sfreq=64.0)
    factory = lambda s: EncoderClassifierWrapper(
        CSPEncoder(s, CSPHParams(n_components=2)),
        PipelineClassifier(classifier=SVMClassifier(), param_grid={'clf__C': [0.1, 10.0]}, n_jobs=1))
    lazy = LazyModel('csp_svm', factory)
    lazy.instantiate(specs)
    *_, fit_info = execute_run(lazy, X[:30], y[:30], X[30:], y[30:])
    assert fit_info['chosen']['clf__C'] in (0.1, 10.0)
