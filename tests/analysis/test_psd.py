# tests/analysis/test_psd.py
import numpy as np
import pytest

from src.analysis.psd import (
    BANDS,
    compute_psd,
    band_power,
    relative_band_power,
    band_ratio,
    dominant_frequency,
    class_psd,
    class_spectral_asymmetry,
)


class TestComputePSD:
    def test_shapes(self, eeg):
        X, y, sfreq, _ = eeg
        r = compute_psd(X, sfreq)
        assert r.freqs.ndim == 1
        assert r.psd.shape == (X.shape[0], X.shape[1], len(r.freqs))

    def test_freqs_positive(self, eeg):
        X, y, sfreq, _ = eeg
        r = compute_psd(X, sfreq)
        assert (r.freqs >= 0).all()

    def test_nyquist_limit(self, eeg):
        X, y, sfreq, _ = eeg
        r = compute_psd(X, sfreq)
        assert r.freqs.max() <= sfreq / 2.0 + 1.0

    def test_psd_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        r = compute_psd(X, sfreq)
        assert (r.psd >= 0).all()

    def test_nperseg_clip(self, eeg):
        X, y, sfreq, _ = eeg
        r = compute_psd(X, sfreq, nperseg=10_000)  # larger than n_times — must not crash
        assert r.psd.shape[0] == X.shape[0]


class TestBandPower:
    def test_keys(self, eeg):
        X, y, sfreq, _ = eeg
        bp = band_power(X, sfreq)
        assert set(bp.keys()) == set(BANDS.keys())

    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        bp = band_power(X, sfreq)
        assert bp['alpha'].shape == (X.shape[0], X.shape[1])

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        for v in band_power(X, sfreq).values():
            assert (v >= 0).all()

    def test_custom_band(self, eeg):
        X, y, sfreq, _ = eeg
        bp = band_power(X, sfreq, bands={'mu': (8.0, 12.0)})
        assert list(bp.keys()) == ['mu']


class TestRelativeBandPower:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        rbp = relative_band_power(X, sfreq)
        assert rbp['alpha'].shape == (X.shape[0], X.shape[1])

    def test_values_in_range(self, eeg):
        X, y, sfreq, _ = eeg
        for v in relative_band_power(X, sfreq).values():
            assert (v >= 0).all()
            assert (v <= 1.0 + 1e-6).all()

    def test_sum_lte_one(self, eeg):
        # BANDS cover 0.5-45 Hz; total_fmax=50 Hz → sum should be < 1.0
        X, y, sfreq, _ = eeg
        rbp = relative_band_power(X, sfreq)
        total = sum(rbp[k].mean() for k in rbp)
        assert 0.5 <= total <= 1.0


class TestBandRatio:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = band_ratio(X, sfreq, numerator=(4.0, 8.0), denominator=(13.0, 30.0))
        assert r.shape == (X.shape[0], X.shape[1])

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        r = band_ratio(X, sfreq, numerator=(4.0, 8.0), denominator=(13.0, 30.0))
        assert (r >= 0).all()


class TestDominantFrequency:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        df = dominant_frequency(X, sfreq)
        assert df.shape == (X.shape[0], X.shape[1])

    def test_in_range(self, eeg):
        X, y, sfreq, _ = eeg
        fmin, fmax = 1.0, 40.0
        df = dominant_frequency(X, sfreq, fmin=fmin, fmax=fmax)
        assert (df >= fmin).all()
        assert (df <= fmax).all()

    def test_known_peak(self):
        sfreq = 256.0
        n_times = 512
        t = np.arange(n_times) / sfreq
        # single-frequency sinusoid at 10 Hz
        X = np.sin(2 * np.pi * 10.0 * t)[np.newaxis, np.newaxis, :]
        df = dominant_frequency(X, sfreq, fmin=1.0, fmax=40.0)
        assert abs(float(df[0, 0]) - 10.0) < 2.0


class TestClassPSD:
    def test_labels(self, eeg):
        X, y, sfreq, _ = eeg
        r = class_psd(X, y, sfreq)
        assert set(r.per_class.keys()) == {'A', 'B'}

    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = class_psd(X, y, sfreq)
        assert r.per_class['A'].shape == (X.shape[1], len(r.freqs))

    def test_nonnegative(self, eeg):
        X, y, sfreq, _ = eeg
        r = class_psd(X, y, sfreq)
        for v in r.per_class.values():
            assert (v >= 0).all()


class TestClassSpectralAsymmetry:
    def test_shape(self, eeg):
        X, y, sfreq, _ = eeg
        r = class_spectral_asymmetry(X, y, sfreq)
        assert r.asymmetry.shape == (X.shape[1], len(r.freqs))

    def test_range(self, eeg):
        X, y, sfreq, _ = eeg
        r = class_spectral_asymmetry(X, y, sfreq)
        assert (r.asymmetry >= -1.0 - 1e-6).all()
        assert (r.asymmetry <= 1.0 + 1e-6).all()

    def test_antisymmetric(self, eeg):
        X, y, sfreq, _ = eeg
        r_ab = class_spectral_asymmetry(X, y, sfreq, class_a='A', class_b='B')
        r_ba = class_spectral_asymmetry(X, y, sfreq, class_a='B', class_b='A')
        np.testing.assert_allclose(r_ab.asymmetry, -r_ba.asymmetry, atol=1e-5)

    def test_bad_class_raises(self, eeg):
        X, y, sfreq, _ = eeg
        with pytest.raises(KeyError):
            class_spectral_asymmetry(X, y, sfreq, class_a='Z')
