# tests/analysis/test_spectral.py
import numpy as np

from src.analysis.spectral import spectral_features


class TestSpectralFeatures:
    def test_shapes(self, eeg):
        X, y, sfreq, _ = eeg
        sf = spectral_features(X, sfreq)
        expected = (X.shape[0], X.shape[1])
        assert sf.centroid.shape   == expected
        assert sf.bandwidth.shape  == expected
        assert sf.rolloff.shape    == expected
        assert sf.skewness.shape   == expected
        assert sf.kurtosis.shape   == expected

    def test_centroid_in_range(self, eeg):
        X, y, sfreq, _ = eeg
        fmin, fmax = 1.0, 40.0
        sf = spectral_features(X, sfreq, fmin=fmin, fmax=fmax)
        assert (sf.centroid >= fmin).all()
        assert (sf.centroid <= fmax).all()

    def test_bandwidth_positive(self, eeg):
        X, y, sfreq, _ = eeg
        sf = spectral_features(X, sfreq)
        assert (sf.bandwidth >= 0).all()

    def test_rolloff_in_range(self, eeg):
        X, y, sfreq, _ = eeg
        fmin, fmax = 1.0, 40.0
        sf = spectral_features(X, sfreq, fmin=fmin, fmax=fmax)
        assert (sf.rolloff >= fmin).all()
        assert (sf.rolloff <= fmax).all()

    def test_rolloff_above_centroid(self, eeg):
        # rolloff at 85% should generally be at or above centroid
        X, y, sfreq, _ = eeg
        sf = spectral_features(X, sfreq, rolloff_pct=0.85)
        # not strictly guaranteed for every single (trial, channel), but true on average
        assert sf.rolloff.mean() >= sf.centroid.mean() - 1.0

    def test_low_freq_signal_has_low_centroid(self):
        sfreq = 256.0
        n_times = 512
        t = np.arange(n_times) / sfreq
        # 3 Hz signal (delta band)
        X = np.sin(2 * np.pi * 3.0 * t)[np.newaxis, np.newaxis, :]
        sf = spectral_features(X, sfreq, fmin=1.0, fmax=40.0)
        assert float(sf.centroid[0, 0]) < 10.0
