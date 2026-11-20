# tests/preprocessing/test_channel_standardization.py
"""ChannelStandardization: one mean and one std per channel over the training trials and time points."""
import copy

import numpy as np
import pytest

from src.experiments.yaml import validate_experiment_config
from src.preprocessing.transforms.normalization import ChannelStandardization
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry

AutoDiscoveryRegistry.discover()


def _trials(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 5, 40)) * np.arange(1.0, 6.0)[None, :, None] + np.arange(5.0)[None, :, None]


def _formula(train, X, ddof):
    """EEG-SimpleConv's standardisation: train.transpose(1, 2).reshape(-1, n_chan), its mean and std per column."""
    flat = train.transpose(0, 2, 1).reshape(-1, train.shape[1])
    mean, std = flat.mean(axis=0), flat.std(axis=0, ddof=ddof)
    return (X - mean[None, :, None]) / std[None, :, None]


@pytest.mark.parametrize('ddof', [1, 0])
def test_the_training_statistics_on_every_split(ddof):
    X_train, X_val, X_test = _trials(30, 0), _trials(8, 1), _trials(10, 2)
    y = lambda X: np.zeros(len(X))
    out_train, _, out_val, _, out_test, _ = ChannelStandardization(ddof=ddof)(
        X_train, y(X_train), X_val, y(X_val), X_test, y(X_test))
    for out, X in ((out_train, X_train), (out_val, X_val), (out_test, X_test)):
        np.testing.assert_allclose(out, _formula(X_train, X, ddof), rtol=1e-12, atol=1e-12)


def test_the_default_is_the_unbiased_std_and_float32_stays_float32():
    X = _trials(30, 0).astype(np.float32)
    out = ChannelStandardization().fit_transform(X)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, _formula(X.astype(np.float64), X.astype(np.float64), 1), rtol=1e-5, atol=1e-5)


def test_a_flat_channel_is_only_centred():
    X = _trials(30, 0)
    X[:, 2] = 3.0
    out = ChannelStandardization().fit_transform(X)
    assert np.isfinite(out).all() and np.array_equal(out[:, 2], np.zeros_like(out[:, 2]))


@pytest.mark.parametrize('ddof', [-1, 1.0, True])
def test_ddof_is_a_non_negative_integer(ddof):
    with pytest.raises(ValueError, match='ddof'):
        ChannelStandardization(ddof=ddof)


def test_a_split_step_after_the_euclidean_alignment():
    spec = {
        'dataset': {'DummySyntheticDataset': {'subjects': [1, 2], 'n_trials_per_subject': 20, 'n_channels': 4,
                                              'n_times': 64, 'sfreq': 128.0}},
        'preprocessing': {'trials': {'epoching': {'EventEpoching': {}}},
                          'split': [{'EuclideanAlignment': {'test_reference': 'test'}},
                                    {'ChannelStandardization': {}}]},
        'evaluation': {'IntraSubjectFixedEvaluator': {}},
        'model': {'EncoderClassifierWrapper': {
            'encoder': {'HjorthEncoder': {'specs': '$specs', 'hparams': {'HjorthHParams': {}}}},
            'classifier': {'SVMClassifier': {}}}},
    }
    assert validate_experiment_config(spec).issues == []
    wrong = copy.deepcopy(spec)
    wrong['preprocessing']['split'][1] = {'ChannelStandardization': {'ddof': 'one'}}
    assert validate_experiment_config(wrong).issues
