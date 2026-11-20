# tests/analysis/test_temporal.py
import numpy as np
import pytest

from src.analysis.temporal import (
    hjorth,
    rms,
    peak_to_peak,
    zero_crossing_rate,
    waveform_length,
    erp,
)


class TestHjorth:
    def test_shapes(self, eeg):
        X, y, sfreq, _ = eeg
        hp = hjorth(X)
        assert hp.activity.shape   == (X.shape[0], X.shape[1])
        assert hp.mobility.shape   == (X.shape[0], X.shape[1])
        assert hp.complexity.shape == (X.shape[0], X.shape[1])

    def test_activity_positive(self, eeg):
        X, y, sfreq, _ = eeg
        assert (hjorth(X).activity >= 0).all()

    def test_mobility_positive(self, eeg):
        X, y, sfreq, _ = eeg
        assert (hjorth(X).mobility >= 0).all()

    def test_complexity_positive(self, eeg):
        X, y, sfreq, _ = eeg
        assert (hjorth(X).complexity >= 0).all()

    def test_activity_equals_variance(self, eeg):
        X, y, sfreq, _ = eeg
        hp = hjorth(X)
        np.testing.assert_allclose(hp.activity, X.var(axis=-1), rtol=1e-5)

    def test_high_freq_higher_mobility(self):
        sfreq, n_times = 256.0, 512
        t = np.arange(n_times) / sfreq
        X_low  = np.sin(2 * np.pi *  2.0 * t)[np.newaxis, np.newaxis, :]
        X_high = np.sin(2 * np.pi * 40.0 * t)[np.newaxis, np.newaxis, :]
        assert hjorth(X_high).mobility[0, 0] > hjorth(X_low).mobility[0, 0]


class TestRMS:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        assert rms(X).shape == (X.shape[0], X.shape[1])

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        assert (rms(X) >= 0).all()

    def test_known_value(self):
        # sin wave: RMS = 1/sqrt(2)
        n_times = 1024
        t = np.arange(n_times) / 256.0
        X = np.sin(2 * np.pi * 10.0 * t)[np.newaxis, np.newaxis, :]
        np.testing.assert_allclose(rms(X)[0, 0], 1.0 / np.sqrt(2), atol=0.01)


class TestPeakToPeak:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        assert peak_to_peak(X).shape == (X.shape[0], X.shape[1])

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        assert (peak_to_peak(X) >= 0).all()

    def test_known_value(self):
        X = np.array([[[0.0, 1.0, -1.0, 0.5]]])
        np.testing.assert_allclose(peak_to_peak(X)[0, 0], 2.0)


class TestZeroCrossingRate:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        assert zero_crossing_rate(X).shape == (X.shape[0], X.shape[1])

    def test_range(self, eeg):
        X, y, sfreq, _ = eeg
        zcr = zero_crossing_rate(X)
        assert (zcr >= 0).all()
        assert (zcr <= 1).all()

    def test_high_freq_higher_zcr(self):
        sfreq, n_times = 256.0, 512
        t = np.arange(n_times) / sfreq
        X_low  = np.sin(2 * np.pi *  2.0 * t)[np.newaxis, np.newaxis, :]
        X_high = np.sin(2 * np.pi * 40.0 * t)[np.newaxis, np.newaxis, :]
        assert zero_crossing_rate(X_high)[0, 0] > zero_crossing_rate(X_low)[0, 0]


class TestWaveformLength:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        assert waveform_length(X).shape == (X.shape[0], X.shape[1])

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        assert (waveform_length(X) >= 0).all()

    def test_flat_signal_zero(self):
        X = np.ones((2, 3, 100))[np.newaxis]
        assert (waveform_length(X.reshape(1, 1, -1)) == pytest.approx(0.0))

    def test_normalize_false_larger(self, eeg):
        X, y, sfreq, _ = eeg
        wl_norm   = waveform_length(X, normalize=True)
        wl_unnorm = waveform_length(X, normalize=False)
        assert (wl_unnorm >= wl_norm).all()


class TestERP:
    def test_keys(self, eeg):
        X, y, sfreq, _ = eeg
        r = erp(X, y)
        assert set(r.keys()) == {'A', 'B'}

    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = erp(X, y)
        assert r['A'].shape == (X.shape[1], X.shape[2])

    def test_mean_correct(self, eeg):
        X, y, sfreq, _ = eeg
        r = erp(X, y)
        np.testing.assert_allclose(r['A'], X[y == 'A'].mean(axis=0), rtol=1e-5)
