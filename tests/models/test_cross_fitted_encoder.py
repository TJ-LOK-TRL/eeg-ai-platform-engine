# tests/models/test_cross_fitted_encoder.py
"""
fit_transform() and the out-of-fold training features of CrossFittedEncoder:
  - fit_transform() gives exactly what fit() then extract_features() gave, for encoders, decorators and models;
  - each training trial's features come from an encoder fitted on the other folds, new trials'
    from the encoder fitted on all of them;
  - the cross-fit reaches the next step through every decorator, inside or outside it;
  - the YAML builds it, and it enters the fingerprint.
"""
import copy
from dataclasses import dataclass

import numpy as np
import pytest
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data.data_specs import DataSpecs
from src.experiments.yaml import validate_experiment_config
from src.experiments.yaml.model_loader import ModelYamlLoader
from src.models.classifiers.lda_classifier import LDAClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.core.base_encoder import BaseEncoder
from src.models.core.base_hparams import BaseHParams
from src.models.encoders.augmented_covariance_encoder import AugmentedCovarianceEncoder, AugmentedCovarianceHParams
from src.models.encoders.csp_encoder import CSPEncoder, CSPHParams
from src.models.encoders.fbcsp_encoder import FBCSPEncoder, FBCSPHParams
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.encoders.itc_encoder import ITCEncoder, ITCHParams
from src.models.encoders.riemannian_encoder import RiemannianEncoder, RiemannianHParams
from src.models.fusion.feature_level_fusion import FeatureLevelFusion
from src.models.search_splits.search_split import StratifiedFolds, StratifiedHoldout
from src.models.wrappers.cached_encoder import CachedEncoder
from src.models.wrappers.cached_trial_features import CachedTrialFeatures
from src.models.wrappers.cross_fitted_encoder import CrossFittedEncoder
from src.models.wrappers.dimensionality_reducer_encoder import DimensionalityReducerEncoder
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.models.wrappers.filter_bank_encoder import FilterBankEncoder
from src.models.wrappers.sliding_encoder import SlidingEncoder
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector

AutoDiscoveryRegistry.discover()

SPECS = DataSpecs(n_channels=4, n_classes=2, n_times=256, sfreq=128.0)
FOLDS = StratifiedFolds(n_splits=5, shuffle=True, seed=42)
BANDS = [(8.0, 16.0), (16.0, 32.0)]


def _data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array(['a', 'b'] * (n // 2))
    X = rng.standard_normal((n, SPECS.n_channels, SPECS.n_times))
    X[y == 'b', 0] *= 2.0
    return X, y


@dataclass
class _ProbeHParams(BaseHParams):
    pass


class _ClassVariance(BaseEncoder[_ProbeHParams]):
    """A small supervised encoder: the distance of each trial's channel variances to each class's training mean."""

    def trial_features(self, X):
        return X.var(axis=-1)

    def fit_from_trial_features(self, features_train, y_train):
        self._means = np.stack([features_train[y_train == c].mean(axis=0) for c in np.unique(y_train)])

    def transform_from_trial_features(self, features):
        return np.linalg.norm(features[:, None, :] - self._means[None], axis=-1)


def _probe():
    return _ClassVariance(SPECS, _ProbeHParams())


def _out_of_fold_by_hand(make, X, y):
    """Each fold transformed by an encoder fitted on the others, through fit() and extract_features()."""
    features = None
    for others, held_out in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y):
        encoder = make()
        encoder.fit(X[others], y[others])
        part = encoder.extract_features(X[held_out])
        if features is None:
            features = np.empty((len(y), *part.shape[1:]), dtype=part.dtype)
        features[held_out] = part
    return features


# ── fit_transform() is fit() then extract_features() ─────────────────────────

ITC_SPECS = DataSpecs(n_channels=3, n_classes=4, n_times=96, sfreq=64.0)
ITC_HP = dict(fmin=2.0, fmax=20.0, n_freqs=6, cycles_ratio=0.5, crop_start=0.25, n_top=4, n_jobs=1)

ENCODERS = {
    'Hjorth':     lambda tmp: HjorthEncoder(SPECS, HjorthHParams()),
    'CSP':        lambda tmp: CSPEncoder(SPECS, CSPHParams(n_components=4)),
    'FBCSP':      lambda tmp: FBCSPEncoder(SPECS, FBCSPHParams()),
    'Riemannian': lambda tmp: RiemannianEncoder(SPECS, RiemannianHParams()),
    'AugmentedCovariance': lambda tmp: AugmentedCovarianceEncoder(SPECS, AugmentedCovarianceHParams(half_windows=False)),
    'CachedTrialFeatures(CSP)': lambda tmp: CachedTrialFeatures(CSPEncoder(SPECS, CSPHParams(n_components=4)), cache_dir=str(tmp)),
    'CachedEncoder(CSP)':       lambda tmp: CachedEncoder(CSPEncoder(SPECS, CSPHParams(n_components=4)), cache_dir=str(tmp)),
    'PCA(CSP)':   lambda tmp: DimensionalityReducerEncoder(CSPEncoder(DataSpecs(3, 2, 256, 128.0), CSPHParams(n_components=2)), n_components=3),
    'FilterBank(CSP)': lambda tmp: FilterBankEncoder(lambda: CSPEncoder(SPECS, CSPHParams(n_components=4)), bands=BANDS, sfreq=SPECS.sfreq),
    'Sliding(CSP)':    lambda tmp: SlidingEncoder(lambda: CSPEncoder(SPECS, CSPHParams(n_components=4)), n_windows=3),
}


@pytest.mark.parametrize('name', ENCODERS)
def test_fit_transform_is_fit_then_extract_features(name, tmp_path):
    X, y = _data()
    before = ENCODERS[name](tmp_path / 'a')
    before.fit(X, y)
    expected = before.extract_features(X)
    now = ENCODERS[name](tmp_path / 'b')
    features = now.fit_transform(X, y)
    np.testing.assert_array_equal(features, expected)
    X_test, _ = _data(seed=1)
    np.testing.assert_array_equal(now.extract_features(X_test), before.extract_features(X_test))


def test_itc_fit_transform_is_fit_then_extract_features():
    X, y = _itc_data()
    before = ITCEncoder(ITC_SPECS, ITCHParams(**ITC_HP))
    before.fit(X, y)
    np.testing.assert_array_equal(ITCEncoder(ITC_SPECS, ITCHParams(**ITC_HP)).fit_transform(X, y),
                                  before.extract_features(X))


def test_the_wrapper_and_the_fusion_fit_as_before():
    X, y = _data()
    X_test, _ = _data(seed=1)
    encoder, classifier = CSPEncoder(SPECS, CSPHParams(n_components=4)), LDAClassifier()
    encoder.fit(X, y)
    classifier.fit(encoder.extract_features(X), y)
    wrapper = EncoderClassifierWrapper(CSPEncoder(SPECS, CSPHParams(n_components=4)), LDAClassifier())
    wrapper.fit(X, y)
    np.testing.assert_array_equal(wrapper.predict_proba(X_test), classifier.predict_proba(encoder.extract_features(X_test)))

    encoders = [CSPEncoder(SPECS, CSPHParams(n_components=4)), HjorthEncoder(SPECS, HjorthHParams())]
    for e in encoders:
        e.fit(X, y)
    scalers = [StandardScaler().fit(e.extract_features(X)) for e in encoders]
    fused = lambda Z: np.concatenate([s.transform(e.extract_features(Z)) for s, e in zip(scalers, encoders)], axis=1)
    classifier = LDAClassifier()
    classifier.fit(fused(X), y)
    fusion = FeatureLevelFusion([CSPEncoder(SPECS, CSPHParams(n_components=4)), HjorthEncoder(SPECS, HjorthHParams())],
                                LDAClassifier())
    np.testing.assert_array_equal(fusion.fit_transform(X, y), fused(X))
    np.testing.assert_array_equal(fusion.extract_features(X_test), fused(X_test))
    np.testing.assert_array_equal(fusion.predict(X_test), classifier.predict(fused(X_test)))


# ── the out-of-fold training features ────────────────────────────────────────

def _itc_data(n=24, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n // 4)
    rng.shuffle(y)
    return rng.standard_normal((n, ITC_SPECS.n_channels, ITC_SPECS.n_times)), y


@pytest.mark.parametrize('make, data', [
    (_probe, _data),
    (lambda: ITCEncoder(ITC_SPECS, ITCHParams(**ITC_HP)), _itc_data),
], ids=['probe', 'ITC'])
def test_training_features_out_of_fold_and_new_trials_from_all(make, data):
    X, y = data()
    X_test, _ = data(seed=1)
    cross_fitted = CrossFittedEncoder(make(), FOLDS)
    np.testing.assert_array_equal(cross_fitted.fit_transform(X, y), _out_of_fold_by_hand(make, X, y))
    plain = make()
    plain.fit(X, y)
    np.testing.assert_array_equal(cross_fitted.extract_features(X_test), plain.extract_features(X_test))
    # fit() then extract_features() stays in-sample
    in_sample = CrossFittedEncoder(make(), FOLDS)
    in_sample.fit(X, y)
    np.testing.assert_array_equal(in_sample.extract_features(X), plain.extract_features(X))


def test_a_holdout_does_not_hold_out_every_trial():
    X, y = _data()
    with pytest.raises(ValueError, match='exactly once'):
        CrossFittedEncoder(_probe(), StratifiedHoldout(test_size=0.25)).fit_transform(X, y)


PCA_SPECS = DataSpecs(n_channels=3, n_classes=2, n_times=256, sfreq=128.0)

# (cross-fitted, the same without the cross-fit): the decorators outside and inside it
COMPOSITIONS = {
    'CrossFitted':                    (lambda t: CrossFittedEncoder(_probe(), FOLDS), lambda t: _probe()),
    'CachedTrialFeatures(CrossFitted)': (lambda t: CachedTrialFeatures(CrossFittedEncoder(_probe(), FOLDS), cache_dir=str(t)),
                                         lambda t: CachedTrialFeatures(_probe(), cache_dir=str(t))),
    'CrossFitted(CachedTrialFeatures)': (lambda t: CrossFittedEncoder(CachedTrialFeatures(_probe(), cache_dir=str(t)), FOLDS),
                                         lambda t: CachedTrialFeatures(_probe(), cache_dir=str(t))),
    'CachedEncoder(CrossFitted)':     (lambda t: CachedEncoder(CrossFittedEncoder(_probe(), FOLDS), cache_dir=str(t)),
                                       lambda t: CachedEncoder(_probe(), cache_dir=str(t))),
    'PCA(CrossFitted)':  (lambda t: DimensionalityReducerEncoder(CrossFittedEncoder(_ClassVariance(PCA_SPECS, _ProbeHParams()), FOLDS), 3),
                          lambda t: DimensionalityReducerEncoder(_ClassVariance(PCA_SPECS, _ProbeHParams()), 3)),
    'CrossFitted(PCA)':  (lambda t: CrossFittedEncoder(DimensionalityReducerEncoder(_ClassVariance(PCA_SPECS, _ProbeHParams()), 3), FOLDS),
                          lambda t: DimensionalityReducerEncoder(_ClassVariance(PCA_SPECS, _ProbeHParams()), 3)),
    'FilterBank(CrossFitted)': (lambda t: FilterBankEncoder(lambda: CrossFittedEncoder(_probe(), FOLDS), BANDS, SPECS.sfreq),
                                lambda t: FilterBankEncoder(_probe, BANDS, SPECS.sfreq)),
    'CrossFitted(FilterBank)': (lambda t: CrossFittedEncoder(FilterBankEncoder(_probe, BANDS, SPECS.sfreq), FOLDS),
                                lambda t: FilterBankEncoder(_probe, BANDS, SPECS.sfreq)),
    'Sliding(CrossFitted)': (lambda t: SlidingEncoder(lambda: CrossFittedEncoder(_probe(), FOLDS), n_windows=3),
                             lambda t: SlidingEncoder(_probe, n_windows=3)),
    'CrossFitted(Sliding)': (lambda t: CrossFittedEncoder(SlidingEncoder(_probe, n_windows=3), FOLDS),
                             lambda t: SlidingEncoder(_probe, n_windows=3)),
}


@pytest.mark.parametrize('name', COMPOSITIONS)
def test_the_cross_fit_reaches_through_every_decorator(name, tmp_path):
    X, y = _data()
    X_test, _ = _data(seed=1)
    make_cross_fitted, make_plain = COMPOSITIONS[name]
    cross_fitted, plain = make_cross_fitted(tmp_path / 'cf'), make_plain(tmp_path / 'plain')
    training = cross_fitted.fit_transform(X, y)
    in_sample = plain.fit_transform(X, y)
    assert training.shape == in_sample.shape
    assert not np.allclose(training, in_sample)
    # only the training features change
    np.testing.assert_array_equal(cross_fitted.extract_features(X_test), plain.extract_features(X_test))


@pytest.mark.parametrize('decorator', [
    lambda e, t: CachedTrialFeatures(e, cache_dir=str(t)),
    lambda e, t: CachedEncoder(e, cache_dir=str(t)),
], ids=['CachedTrialFeatures', 'CachedEncoder'])
def test_a_cache_outside_gives_the_same_out_of_fold_features(decorator, tmp_path):
    X, y = _data()
    expected = CrossFittedEncoder(_probe(), FOLDS).fit_transform(X, y)
    np.testing.assert_array_equal(decorator(CrossFittedEncoder(_probe(), FOLDS), tmp_path).fit_transform(X, y), expected)


def test_the_classifier_learns_from_the_out_of_fold_features():
    X, y = _data()
    X_test, _ = _data(seed=1)
    out_of_fold = CrossFittedEncoder(_probe(), FOLDS).fit_transform(X, y)
    wrapper = EncoderClassifierWrapper(CrossFittedEncoder(_probe(), FOLDS), LDAClassifier())
    wrapper.fit(X, y)
    classifier = LDAClassifier()
    classifier.fit(out_of_fold, y)
    np.testing.assert_array_equal(wrapper.predict_proba(X_test),
                                  classifier.predict_proba(wrapper.encoder.extract_features(X_test)))

    fusion = FeatureLevelFusion([CrossFittedEncoder(_probe(), FOLDS), HjorthEncoder(SPECS, HjorthHParams())], LDAClassifier())
    fused = fusion.fit_transform(X, y)
    np.testing.assert_array_equal(fused[:, :out_of_fold.shape[1]], StandardScaler().fit_transform(out_of_fold))


# ── YAML and fingerprint ─────────────────────────────────────────────────────

ITC_YAML = {'EncoderClassifierWrapper': {
    'encoder': {'CrossFittedEncoder': {
        'encoder': {'ITCEncoder': {'specs': '$specs', 'hparams': {'ITCHParams': ITC_HP}}},
        'folds':   {'StratifiedFolds': {'n_splits': 5, 'shuffle': True, 'seed': 42}},
    }},
    'classifier': {'SVMClassifier': {}},
}}


def _config(model):
    with open('configs/experiments/bci2a_conv1d.yaml') as f:
        config = yaml.safe_load(f)
    config['model'] = copy.deepcopy(model)
    return config


def test_yaml_builds_it_and_the_fingerprint_has_the_folds():
    assert validate_experiment_config(_config(ITC_YAML)).issues == []
    issues = IssueCollector()
    model = ModelYamlLoader.factory(ModelYamlLoader.interpret(copy.deepcopy(ITC_YAML), issues))(ITC_SPECS)
    assert not issues.has_errors
    assert isinstance(model.encoder, CrossFittedEncoder) and model.encoder.folds.get_n_splits() == 5
    plain = EncoderClassifierWrapper(ITCEncoder(ITC_SPECS, ITCHParams(**ITC_HP)), SVMClassifier())
    assert model.fingerprint() != plain.fingerprint() and repr(FOLDS) in model.fingerprint()
    X, y = _itc_data()
    model.clone().fit(X, y)


def test_yaml_rejects_a_wrong_class_for_the_folds():
    wrong = copy.deepcopy(ITC_YAML)
    wrong['EncoderClassifierWrapper']['encoder']['CrossFittedEncoder']['folds'] = {'SVMClassifier': {}}
    issues = validate_experiment_config(_config(wrong)).issues
    assert any(i.severity == 'error' and 'folds' in i.path for i in issues)
