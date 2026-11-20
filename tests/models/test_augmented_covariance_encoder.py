# tests/models/test_augmented_covariance_encoder.py
import numpy as np
import pytest

from src.data.data_specs import DataSpecs
from src.models.encoders import AugmentedCovarianceEncoder, AugmentedCovarianceHParams

N_CH, N_TIMES, SFREQ = 4, 1000, 250.0


def _encoder(**kwargs):
    return AugmentedCovarianceEncoder(DataSpecs(n_channels=N_CH, n_classes=2, n_times=N_TIMES, sfreq=SFREQ),
                                      AugmentedCovarianceHParams(**kwargs))


def _data(n=12, n_times=N_TIMES, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, N_CH, n_times)), np.tile([0, 1], n // 2)


def test_period_lags_are_a_quarter_period_and_four_times_it():
    assert _encoder().band_lags() == [(28, 112), (10, 40), (6, 24), (3, 12), (2, 8)]


def test_fixed_lag_is_32_ms_in_every_band():
    assert _encoder(lag_mode='fixed', half_windows=False).band_lags() == [(8,)] * 5


def test_unknown_lag_mode_is_rejected():
    with pytest.raises(ValueError):
        _encoder(lag_mode='other')


def test_embed_stacks_the_lagged_copies():
    xb = np.arange(10.0).reshape(1, 1, 10)
    out = AugmentedCovarianceEncoder.embed(xb, (2, 4))
    np.testing.assert_array_equal(out[0], [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9]])


def test_capped_scales_lags_to_half_the_window():
    assert AugmentedCovarianceEncoder.capped((28, 112), 500) == (28, 112)
    assert AugmentedCovarianceEncoder.capped((22, 88), 100) == (13, 50)


def test_trial_features_are_spd_blocks_window_major():
    X, _ = _data()
    F = _encoder().trial_features(X)
    assert F.shape == (12, 15, 3 * N_CH, 3 * N_CH)
    assert np.all(np.linalg.eigvalsh(F) > 0)
    assert np.allclose(F, F.swapaxes(-1, -2))


def test_fbacm_has_one_block_per_band_of_order_two():
    X, _ = _data()
    assert _encoder(lag_mode='fixed', half_windows=False).trial_features(X).shape == (12, 5, 2 * N_CH, 2 * N_CH)


def test_trial_features_do_not_depend_on_the_other_trials():
    X, _ = _data()
    enc = _encoder()
    np.testing.assert_allclose(enc.trial_features(X)[3], enc.trial_features(X[3:4])[0])


def test_fit_and_extract_give_one_tangent_vector_per_block():
    X, y = _data()
    enc = _encoder()
    enc.fit(X, y)
    d = 3 * N_CH
    assert enc.extract_features(X).shape == (12, 15 * d * (d + 1) // 2)


def test_short_trials_still_work_with_capped_half_windows():
    X, y = _data(n_times=201)
    enc = AugmentedCovarianceEncoder(DataSpecs(n_channels=N_CH, n_classes=2, n_times=201, sfreq=200.0),
                                     AugmentedCovarianceHParams())
    enc.fit(X, y)
    assert np.isfinite(enc.extract_features(X)).all()
