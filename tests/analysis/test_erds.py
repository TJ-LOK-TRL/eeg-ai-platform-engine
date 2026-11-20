# tests/analysis/test_erds.py
import numpy as np
import pytest

from src.analysis.erds import ERDSResult, ERSPResult, compute_erds, compute_ersp, erds_per_class
from src.analysis.psd import BANDS


@pytest.fixture
def long_eeg():
    """Longer trials needed for windowing: 20 trials, 8 channels, 1024 samples at 256 Hz (4 s)."""
    rng = np.random.default_rng(0)
    X   = rng.standard_normal((20, 8, 1024)).astype(np.float32)
    y   = np.array(['A'] * 10 + ['B'] * 10)
    return X, y, 256.0


class TestComputeERDS:
    def test_returns_erdresult(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_erds(X, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        assert isinstance(r, ERDSResult)

    def test_band_keys(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_erds(X, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        assert set(r.erds.keys()) == set(BANDS.keys())

    def test_erds_shape(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_erds(X, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        assert r.erds['alpha'].shape == (X.shape[0], X.shape[1])

    def test_reference_power_nonnegative(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_erds(X, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        for v in r.reference_power.values():
            assert (v >= 0).all()

    def test_erd_sign_for_power_decrease(self, long_eeg):
        X, y, sfreq = long_eeg
        # active = silence → ERD should be strongly negative
        X_erd = X.copy()
        n_ref = int(1.0 * sfreq)
        n_act = int(1.5 * sfreq)
        X_erd[:, :, n_act:n_act + int(1.5 * sfreq)] *= 0.01  # kill active power
        r = compute_erds(X_erd, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        assert r.erds['alpha'].mean() < 0.0

    def test_ers_sign_for_power_increase(self, long_eeg):
        X, y, sfreq = long_eeg
        X_ers = X.copy()
        n_act = int(1.5 * sfreq)
        X_ers[:, :, n_act:n_act + int(1.5 * sfreq)] *= 10.0  # amplify active
        r = compute_erds(X_ers, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        assert r.erds['alpha'].mean() > 0.0

    def test_short_window_raises(self, long_eeg):
        X, y, sfreq = long_eeg
        with pytest.raises(ValueError, match='window too short'):
            compute_erds(X, sfreq, baseline=(0.0, 0.001), active=(1.5, 3.0))

    def test_custom_bands(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_erds(X, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0),
                         bands={'mu': (8.0, 12.0)})
        assert list(r.erds.keys()) == ['mu']


class TestERDSPerClass:
    def test_structure(self, long_eeg):
        X, y, sfreq = long_eeg
        out = erds_per_class(X, y, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        assert set(out.keys()) == {'A', 'B'}
        for label_dict in out.values():
            assert set(label_dict.keys()) == set(BANDS.keys())

    def test_per_class_shape(self, long_eeg):
        X, y, sfreq = long_eeg
        out = erds_per_class(X, y, sfreq, baseline=(0.0, 1.0), active=(1.5, 3.0))
        for label_dict in out.values():
            for v in label_dict.values():
                assert v.shape == (X.shape[1],)


class TestComputeERSP:
    def test_returns_ersp_result(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_ersp(X, sfreq, baseline=(0.0, 1.0))
        assert isinstance(r, ERSPResult)

    def test_shapes(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_ersp(X, sfreq, baseline=(0.0, 1.0), nperseg=64)
        n_trials, n_channels = X.shape[:2]
        assert r.ersp.shape[0] == n_trials
        assert r.ersp.shape[1] == n_channels
        assert r.ersp.shape[2] == len(r.freqs)
        assert r.ersp.shape[3] == len(r.times)

    def test_freqs_positive(self, long_eeg):
        X, y, sfreq = long_eeg
        r = compute_ersp(X, sfreq, baseline=(0.0, 1.0))
        assert (r.freqs >= 0).all()

    def test_baseline_outside_range_raises(self, long_eeg):
        X, y, sfreq = long_eeg
        with pytest.raises(ValueError, match='baseline'):
            compute_ersp(X, sfreq, baseline=(100.0, 200.0))

    def test_modes(self, long_eeg):
        X, y, sfreq = long_eeg
        for mode in ('percent', 'ratio', 'zscore'):
            r = compute_ersp(X, sfreq, baseline=(0.0, 1.0), mode=mode)
            assert np.isfinite(r.ersp).all()
