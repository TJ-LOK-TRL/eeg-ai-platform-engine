# tests/analysis/test_entropy.py
import numpy as np

from src.analysis.entropy import band_entropy, spectral_entropy
from src.analysis.psd import BANDS


class TestSpectralEntropy:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        se = spectral_entropy(X, sfreq)
        assert se.shape == (X.shape[0], X.shape[1])

    def test_positive(self, eeg):
        X, y, sfreq, _ = eeg
        assert (spectral_entropy(X, sfreq) >= 0).all()

    def test_white_noise_higher_than_sinusoid(self):
        sfreq, n_times = 256.0, 512
        rng = np.random.default_rng(1)
        t   = np.arange(n_times) / sfreq

        X_noise = rng.standard_normal((1, 1, n_times)).astype(np.float32)
        X_sin   = np.sin(2 * np.pi * 10.0 * t)[np.newaxis, np.newaxis, :].astype(np.float32)

        se_noise = spectral_entropy(X_noise, sfreq).mean()
        se_sin   = spectral_entropy(X_sin,   sfreq).mean()
        assert se_noise > se_sin

    def test_custom_frange(self, eeg):
        X, y, sfreq, _ = eeg
        se = spectral_entropy(X, sfreq, fmin=8.0, fmax=30.0)
        assert se.shape == (X.shape[0], X.shape[1])


class TestBandEntropy:
    def test_keys(self, eeg):
        X, y, sfreq, _ = eeg
        be = band_entropy(X, sfreq)
        assert set(be.keys()) == set(BANDS.keys())

    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        be = band_entropy(X, sfreq)
        assert be['alpha'].shape == (X.shape[0], X.shape[1])

    def test_positive(self, eeg):
        X, y, sfreq, _ = eeg
        for v in band_entropy(X, sfreq).values():
            assert (v >= 0).all()
