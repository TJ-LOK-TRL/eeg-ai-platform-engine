# tests/analysis/test_quality.py
import numpy as np
import pytest

from src.analysis.quality import QualityReport, channel_snr, check_quality


class TestCheckQuality:
    def test_clean_data(self, eeg):
        X, y, sfreq, _ = eeg
        qr = check_quality(X, y)
        assert isinstance(qr, QualityReport)
        assert qr.nan_count == 0
        assert qr.inf_count == 0
        assert qr.n_trials   == X.shape[0]
        assert qr.n_channels == X.shape[1]
        assert qr.n_times    == X.shape[2]

    def test_nan_detected(self, eeg):
        X, y, sfreq, _ = eeg
        X_bad = X.copy()
        X_bad[0, 0, 0] = np.nan
        qr = check_quality(X_bad, y)
        assert qr.nan_count == 1

    def test_inf_detected(self, eeg):
        X, y, sfreq, _ = eeg
        X_bad = X.copy()
        X_bad[1, 2, 10] = np.inf
        qr = check_quality(X_bad, y)
        assert qr.inf_count == 1

    def test_bad_trial_flagged(self, eeg):
        X, y, sfreq, _ = eeg
        X_bad = X.copy()
        X_bad[3, :, :] *= 1000.0   # huge amplitude
        qr = check_quality(X_bad, y, amplitude_threshold=float(X.std() * 10))
        assert qr.bad_trial_mask[3]

    def test_flat_channel_flagged(self, eeg):
        X, y, sfreq, _ = eeg
        X_bad = X.copy()
        X_bad[:, 2, :] = 0.0   # dead channel
        qr = check_quality(X_bad, y)
        assert qr.bad_channel_mask[2]
        assert qr.n_bad_channels >= 1

    def test_balanced_classes(self, eeg):
        X, y, sfreq, _ = eeg
        qr = check_quality(X, y)
        assert qr.class_balance == pytest.approx(1.0)

    def test_imbalanced_classes(self, eeg):
        X, y, sfreq, _ = eeg
        y_imb = np.array(['A'] * 2 + ['B'] * 18)
        qr = check_quality(X, y_imb)
        assert qr.class_balance < 0.5

    def test_class_counts(self, eeg):
        X, y, sfreq, _ = eeg
        qr = check_quality(X, y)
        assert qr.class_counts == {'A': 10, 'B': 10}

    def test_explicit_threshold(self, eeg):
        X, y, sfreq, _ = eeg
        qr = check_quality(X, y, amplitude_threshold=0.0)
        assert qr.n_bad_trials == X.shape[0]  # all trials exceed threshold 0

    def test_summary_is_string(self, eeg):
        X, y, sfreq, _ = eeg
        qr = check_quality(X, y)
        s = qr.summary()
        assert isinstance(s, str)
        assert 'trials' in s.lower()

    def test_properties(self, eeg):
        X, y, sfreq, _ = eeg
        qr = check_quality(X, y)
        assert qr.n_bad_trials   == int(qr.bad_trial_mask.sum())
        assert qr.n_bad_channels == int(qr.bad_channel_mask.sum())


class TestChannelSNR:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        snr = channel_snr(X, sfreq)
        assert snr.shape == (X.shape[1],)

    def test_custom_bands(self, eeg):
        X, y, sfreq, _ = eeg
        snr = channel_snr(X, sfreq, signal_bands=[(8.0, 13.0)], noise_bands=[(45.0, 60.0)])
        assert snr.shape == (X.shape[1],)

    def test_low_sfreq_no_crash(self):
        rng   = np.random.default_rng(0)
        X     = rng.standard_normal((10, 4, 128)).astype(np.float32)
        sfreq = 64.0  # low sfreq: nyquist = 32 Hz, below default noise band
        snr   = channel_snr(X, sfreq)
        assert snr.shape == (4,)
        assert np.isfinite(snr).all()
