# tests/analysis/test_connectivity.py
import numpy as np
import pytest

from src.analysis.connectivity import channel_correlation, phase_locking_value, spectral_coherence


class TestChannelCorrelation:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = channel_correlation(X)
        assert r.shape == (X.shape[1], X.shape[1])

    def test_symmetric(self, eeg):
        X, y, sfreq, _ = eeg
        r = channel_correlation(X)
        np.testing.assert_allclose(r, r.T, atol=1e-6)

    def test_diagonal_one(self, eeg):
        X, y, sfreq, _ = eeg
        r = channel_correlation(X)
        np.testing.assert_allclose(np.diag(r), 1.0, atol=1e-4)

    def test_range(self, eeg):
        X, y, sfreq, _ = eeg
        r = channel_correlation(X)
        assert (r >= -1.0 - 1e-6).all()
        assert (r <=  1.0 + 1e-6).all()

    def test_identical_channels_correlate_one(self):
        rng = np.random.default_rng(0)
        sig = rng.standard_normal((10, 1, 256))
        X   = np.concatenate([sig, sig], axis=1)  # duplicate channel
        r   = channel_correlation(X)
        assert r[0, 1] == pytest.approx(1.0, abs=1e-4)

    def test_flat_channel_handled(self, eeg):
        X, y, sfreq, _ = eeg
        X_bad = X.copy()
        X_bad[:, 0, :] = 0.0
        r = channel_correlation(X_bad)   # must not crash
        assert r.shape == (X.shape[1], X.shape[1])


class TestSpectralCoherence:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = spectral_coherence(X, sfreq)
        assert r.shape == (X.shape[1], X.shape[1])

    def test_symmetric(self, eeg):
        X, y, sfreq, _ = eeg
        r = spectral_coherence(X, sfreq)
        np.testing.assert_allclose(r, r.T, atol=1e-6)

    def test_diagonal_one(self, eeg):
        X, y, sfreq, _ = eeg
        r = spectral_coherence(X, sfreq)
        np.testing.assert_allclose(np.diag(r), 1.0, atol=1e-6)

    def test_range(self, eeg):
        X, y, sfreq, _ = eeg
        r = spectral_coherence(X, sfreq)
        assert (r >= 0.0 - 1e-6).all()
        assert (r <= 1.0 + 1e-6).all()

    def test_identical_channels_coherence_one(self):
        rng = np.random.default_rng(0)
        sig = rng.standard_normal((5, 1, 256))
        X   = np.concatenate([sig, sig], axis=1)
        r   = spectral_coherence(X, 256.0)
        assert r[0, 1] == pytest.approx(1.0, abs=1e-4)


class TestPhaseLockingValue:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = phase_locking_value(X, sfreq)
        assert r.shape == (X.shape[1], X.shape[1])

    def test_symmetric(self, eeg):
        X, y, sfreq, _ = eeg
        r = phase_locking_value(X, sfreq)
        np.testing.assert_allclose(r, r.T, atol=1e-6)

    def test_diagonal_one(self, eeg):
        X, y, sfreq, _ = eeg
        r = phase_locking_value(X, sfreq)
        np.testing.assert_allclose(np.diag(r), 1.0, atol=1e-6)

    def test_range(self, eeg):
        X, y, sfreq, _ = eeg
        r = phase_locking_value(X, sfreq)
        assert (r >= 0.0 - 1e-6).all()
        assert (r <= 1.0 + 1e-6).all()

    def test_synchronized_channels_high_plv(self):
        sfreq, n_times, n_trials = 256.0, 512, 10
        t = np.arange(n_times) / sfreq
        base = np.sin(2 * np.pi * 10.0 * t)
        # same phase signal in both channels
        X = np.stack([base, base], axis=0)[np.newaxis].repeat(n_trials, axis=0)
        r = phase_locking_value(X, sfreq, fmin=8.0, fmax=13.0)
        assert r[0, 1] > 0.9

    def test_independent_channels_low_plv(self):
        rng = np.random.default_rng(42)
        sfreq, n_times, n_trials = 256.0, 512, 20
        X = rng.standard_normal((n_trials, 2, n_times)).astype(np.float32)
        r = phase_locking_value(X, sfreq, fmin=8.0, fmax=13.0)
        assert r[0, 1] < 0.5
