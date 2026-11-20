# src/analysis/connectivity.py
from __future__ import annotations

import numpy as np
from scipy.signal import butter, coherence as _coherence, filtfilt, hilbert


def _bandpass(X: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    nyq = sfreq / 2.0
    lo  = max(fmin / nyq, 1e-4)
    hi  = min(fmax / nyq, 1.0 - 1e-4)
    b, a = butter(4, [lo, hi], btype='band')
    return filtfilt(b, a, X, axis=-1)


def channel_correlation(X: np.ndarray) -> np.ndarray:
    """Mean Pearson correlation matrix across trials.

    X: (n_trials, n_channels, n_times)
    Returns (n_channels, n_channels). Symmetric, diagonal = 1.0.
    High off-diagonal values indicate redundant channels or volume conduction.
    """
    n_trials, n_channels, _ = X.shape
    corr_sum = np.zeros((n_channels, n_channels))
    for t in range(n_trials):
        with np.errstate(invalid='ignore'):
            c = np.corrcoef(X[t])
            c = np.nan_to_num(c, nan=0.0)
        corr_sum += c
    return corr_sum / n_trials


def spectral_coherence(
    X: np.ndarray,
    sfreq: float,
    fmin: float = 8.0,
    fmax: float = 30.0,
    nperseg: int = 256,
) -> np.ndarray:
    """Mean magnitude-squared coherence between all channel pairs in [fmin, fmax].

    X: (n_trials, n_channels, n_times)
    Returns (n_channels, n_channels). Values in [0, 1]; diagonal = 1.0.
    High coherence between two channels suggests common oscillatory drive.
    """
    n_trials, n_channels, n_times = X.shape
    nperseg  = min(nperseg, n_times)
    coh_sum  = np.zeros((n_channels, n_channels))

    for t in range(n_trials):
        coh_t = np.ones((n_channels, n_channels))
        for i in range(n_channels):
            for j in range(i + 1, n_channels):
                freqs, coh = _coherence(X[t, i], X[t, j], fs=sfreq, nperseg=nperseg)
                mask = (freqs >= fmin) & (freqs <= fmax)
                val  = float(coh[mask].mean()) if mask.any() else 0.0
                coh_t[i, j] = val
                coh_t[j, i] = val
        coh_sum += coh_t

    return coh_sum / n_trials


def phase_locking_value(
    X: np.ndarray,
    sfreq: float,
    fmin: float = 8.0,
    fmax: float = 13.0,
) -> np.ndarray:
    """Within-trial Phase Locking Value (PLV) between all channel pairs, averaged over trials.

    PLV_ij = |mean_t( exp(i * (phi_i(t) - phi_j(t))) )|

    X: (n_trials, n_channels, n_times)
    Returns (n_channels, n_channels). Values in [0, 1]; diagonal = 1.0.
    High PLV indicates stable phase relationship (synchrony) between channels.
    """
    X_filt = _bandpass(X, sfreq, fmin, fmax)
    phase  = np.angle(hilbert(X_filt, axis=-1))  # (n_trials, n_channels, n_times)

    n_trials, n_channels, _ = X.shape
    plv_sum = np.zeros((n_channels, n_channels))

    for t in range(n_trials):
        phi = phase[t]                                       # (n_channels, n_times)
        diff = phi[:, np.newaxis, :] - phi[np.newaxis, :, :]  # (n_ch, n_ch, n_times)
        plv_sum += np.abs(np.mean(np.exp(1j * diff), axis=-1))

    result = plv_sum / n_trials
    np.fill_diagonal(result, 1.0)
    return result
