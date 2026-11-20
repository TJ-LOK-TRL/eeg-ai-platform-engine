# tests/analysis/test_spatial.py
import numpy as np
import pytest

from src.analysis.spatial import channel_power_map, class_power_map, lateralization_index


class TestLateralizationIndex:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        li = lateralization_index(X, sfreq, left_indices=[0, 2], right_indices=[1, 3])
        assert li.shape == (X.shape[0],)

    def test_range(self, eeg):
        X, y, sfreq, _ = eeg
        li = lateralization_index(X, sfreq, left_indices=[0, 2], right_indices=[1, 3])
        assert (li >= -1.0 - 1e-6).all()
        assert (li <=  1.0 + 1e-6).all()

    def test_left_dominant_positive(self):
        rng   = np.random.default_rng(0)
        sfreq = 256.0
        X     = rng.standard_normal((10, 4, 256)).astype(np.float32)
        X[:, 0:2, :] *= 10.0  # amplify left channels
        li = lateralization_index(X, sfreq, left_indices=[0, 1], right_indices=[2, 3])
        assert li.mean() > 0.0

    def test_right_dominant_negative(self):
        rng   = np.random.default_rng(0)
        sfreq = 256.0
        X     = rng.standard_normal((10, 4, 256)).astype(np.float32)
        X[:, 2:4, :] *= 10.0  # amplify right channels
        li = lateralization_index(X, sfreq, left_indices=[0, 1], right_indices=[2, 3])
        assert li.mean() < 0.0

    def test_custom_band(self, eeg):
        X, y, sfreq, _ = eeg
        li = lateralization_index(X, sfreq, left_indices=[0], right_indices=[1],
                                  band=(8.0, 13.0))
        assert li.shape == (X.shape[0],)


class TestChannelPowerMap:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        cpm = channel_power_map(X, sfreq)
        assert cpm.shape == (X.shape[1],)

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        assert (channel_power_map(X, sfreq) >= 0).all()

    def test_amplified_channel_higher_power(self, eeg):
        X, y, sfreq, _ = eeg
        X_amp = X.copy()
        X_amp[:, 3, :] *= 100.0
        cpm = channel_power_map(X_amp, sfreq)
        assert cpm[3] == cpm.max()


class TestClassPowerMap:
    def test_keys(self, eeg):
        X, y, sfreq, _ = eeg
        cpm = class_power_map(X, y, sfreq)
        assert set(cpm.keys()) == {'A', 'B'}

    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        cpm = class_power_map(X, y, sfreq)
        for v in cpm.values():
            assert v.shape == (X.shape[1],)

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        for v in class_power_map(X, y, sfreq).values():
            assert (v >= 0).all()
