# src/analysis/spectral.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.analysis.psd import compute_psd


@dataclass
class SpectralFeatures:
    """Spectral shape features per trial and channel."""
    centroid:  np.ndarray  # (n_trials, n_channels) — power-weighted mean frequency [Hz]
    bandwidth: np.ndarray  # (n_trials, n_channels) — power-weighted std of frequency [Hz]
    rolloff:   np.ndarray  # (n_trials, n_channels) — freq where rolloff_pct% power reached [Hz]
    skewness:  np.ndarray  # (n_trials, n_channels) — normalized 3rd spectral moment
    kurtosis:  np.ndarray  # (n_trials, n_channels) — normalized 4th spectral moment


def spectral_features(
    X: np.ndarray,
    sfreq: float,
    fmin: float = 1.0,
    fmax: float = 40.0,
    rolloff_pct: float = 0.85,
    nperseg: int = 256,
) -> SpectralFeatures:
    """Compute spectral shape features for each trial and channel.

    X: (n_trials, n_channels, n_times)

    centroid:  frequency centre of mass — shifts up with more high-frequency content.
    bandwidth: spread around centroid — high values indicate broad spectrum.
    rolloff:   frequency below which rolloff_pct% of spectral power is concentrated.
    skewness:  positive = spectral mass skewed above centroid.
    kurtosis:  peakedness of the spectral distribution.
    """
    result = compute_psd(X, sfreq, nperseg=nperseg)
    mask   = (result.freqs >= fmin) & (result.freqs <= fmax)
    freqs  = result.freqs[mask]                       # (n_freqs_r,)
    P      = result.psd[:, :, mask]                   # (n_trials, n_channels, n_freqs_r)
    P_sum  = P.sum(axis=-1, keepdims=True)            # (n_trials, n_channels, 1)
    P_norm = P / (P_sum + 1e-12)                      # normalized to probability

    centroid  = (P_norm * freqs).sum(axis=-1)         # (n_trials, n_channels)

    f_diff    = freqs - centroid[..., np.newaxis]      # (n_trials, n_channels, n_freqs_r)
    bandwidth = np.sqrt((P_norm * f_diff ** 2).sum(axis=-1))

    cumsum      = P.cumsum(axis=-1)                   # (n_trials, n_channels, n_freqs_r)
    threshold   = rolloff_pct * P_sum[..., 0]         # (n_trials, n_channels)
    rolloff_idx = (cumsum < threshold[..., np.newaxis]).sum(axis=-1)
    rolloff_idx = np.clip(rolloff_idx, 0, len(freqs) - 1)
    rolloff     = freqs[rolloff_idx]

    bw3      = bandwidth ** 3
    skewness = (P_norm * f_diff ** 3).sum(axis=-1) / (bw3 + 1e-12)

    bw4      = bandwidth ** 4
    kurtosis = (P_norm * f_diff ** 4).sum(axis=-1) / (bw4 + 1e-12)

    return SpectralFeatures(
        centroid=centroid, bandwidth=bandwidth, rolloff=rolloff,
        skewness=skewness, kurtosis=kurtosis,
    )
