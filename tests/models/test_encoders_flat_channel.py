# tests/models/test_encoders_flat_channel.py
"""
A channel that is flat (constant) during a trial is valid, finite input. Statistics that are 0/0 on
constant values (skewness, kurtosis, correlation, Burg's AR estimate) must come out as 0 instead of
NaN, and trials without a flat channel must keep exactly the features they had.
"""

import numpy as np
import pytest

from src.data.data_specs import DataSpecs
from src.models.encoders.autoregressive_encoder import AutoregressiveEncoder, AutoregressiveHParams
from src.models.encoders.sliding_autoregressive_encoder import SlidingAutoregressiveEncoder, SlidingAutoregressiveHParams
from src.models.encoders.sliding_spectral_encoder import SlidingSpectralEncoder, SlidingSpectralHParams
from src.models.encoders.spectral_encoder import SpectralEncoder, SpectralHParams
from src.models.encoders.tasin_encoder import TasinEncoder, TasinHParams

_SPECS = DataSpecs(n_channels=4, n_classes=2, n_times=256, sfreq=256.0)
_X     = (np.random.default_rng(0).standard_normal((6, 4, 256)) * 3 + 0.7).astype(np.float32)
_Y     = np.array(['left', 'right'] * 3)
_FLAT_TRIALS, _FLAT_CHANNEL = slice(0, 2), 1

_ENCODERS = [
    (SpectralEncoder, SpectralHParams),
    (SlidingSpectralEncoder, SlidingSpectralHParams),
    (AutoregressiveEncoder, AutoregressiveHParams),
    (SlidingAutoregressiveEncoder, SlidingAutoregressiveHParams),
    (TasinEncoder, TasinHParams),
]


def _features(encoder_cls, hparams_cls, X):
    encoder = encoder_cls(_SPECS, hparams_cls())
    encoder.fit(X, _Y)
    return encoder.extract_features(X)


@pytest.mark.parametrize('encoder_cls,hparams_cls', _ENCODERS)
@pytest.mark.parametrize('value', [0.0, 2.5, 0.1])
def test_flat_channel_gives_finite_features(encoder_cls, hparams_cls, value):
    X = _X.copy()
    X[_FLAT_TRIALS, _FLAT_CHANNEL] = value
    flat = _features(encoder_cls, hparams_cls, X)
    assert np.isfinite(flat).all()
    # trials without a flat channel are unaffected
    np.testing.assert_array_equal(flat[2:], _features(encoder_cls, hparams_cls, _X)[2:])


@pytest.mark.parametrize('encoder_cls,hparams_cls', _ENCODERS)
def test_channel_flat_in_every_trial_gives_finite_features(encoder_cls, hparams_cls):
    X = _X.copy()
    X[:, _FLAT_CHANNEL] = 0.0
    assert np.isfinite(_features(encoder_cls, hparams_cls, X)).all()


def test_spectral_shape_statistics_of_a_flat_channel_are_zero():
    X = _X.copy()
    X[_FLAT_TRIALS, _FLAT_CHANNEL] = 0.0
    n_features = 6 + len(SpectralHParams().bands)
    per_channel = _features(SpectralEncoder, SpectralHParams, X).reshape(len(X), _SPECS.n_channels, n_features)
    skew_kurtosis = per_channel[_FLAT_TRIALS, _FLAT_CHANNEL, 4:6]
    np.testing.assert_array_equal(skew_kurtosis, 0.0)


def test_autoregressive_features_of_a_flat_channel_are_zero():
    X = _X.copy()
    X[_FLAT_TRIALS, _FLAT_CHANNEL] = 2.5
    order = AutoregressiveHParams().order
    per_channel = _features(AutoregressiveEncoder, AutoregressiveHParams, X).reshape(len(X), _SPECS.n_channels, order + 1)
    np.testing.assert_array_equal(per_channel[_FLAT_TRIALS, _FLAT_CHANNEL], 0.0)
    assert np.abs(per_channel[2:, _FLAT_CHANNEL]).min() > 0
