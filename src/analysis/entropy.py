# src/analysis/entropy.py
from __future__ import annotations

import warnings

import numpy as np

from src.analysis.psd import BANDS, compute_psd


def spectral_entropy(
    X: np.ndarray,
    sfreq: float,
    fmin: float = 1.0,
    fmax: float = 40.0,
    nperseg: int = 256,
) -> np.ndarray:
    """Shannon entropy of the normalized PSD per trial and channel.

    Returns (n_trials, n_channels).
    Low value: power concentrated in few frequencies (e.g. narrow alpha peak).
    High value: power spread evenly across spectrum (e.g. white noise or complex signal).
    """
    result = compute_psd(X, sfreq, nperseg=nperseg)
    mask   = (result.freqs >= fmin) & (result.freqs <= fmax)
    P      = result.psd[:, :, mask]
    P_norm = P / (P.sum(axis=-1, keepdims=True) + 1e-12)
    return -(P_norm * np.log(P_norm + 1e-12)).sum(axis=-1)


def band_entropy(
    X: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]] = BANDS,
    nperseg: int = 256,
) -> dict[str, np.ndarray]:
    """Shannon entropy of PSD within each frequency band.

    Returns {band_name: ndarray (n_trials, n_channels)}.
    High entropy within a band = power spread uniformly across that band's frequencies.
    Low entropy = sharp peak within the band (e.g. a dominant oscillation).
    """
    result = compute_psd(X, sfreq, nperseg=nperseg)
    out: dict[str, np.ndarray] = {}
    for name, (fmin, fmax) in bands.items():
        mask   = (result.freqs >= fmin) & (result.freqs <= fmax)
        P      = result.psd[:, :, mask]
        P_norm = P / (P.sum(axis=-1, keepdims=True) + 1e-12)
        out[name] = -(P_norm * np.log(P_norm + 1e-12)).sum(axis=-1)
    return out


def _apen_1d(u: np.ndarray, m: int, r: float) -> float:
    N = len(u)

    def phi(m_: int) -> float:
        n = N - m_ + 1
        if n <= 0:
            return 0.0
        templates = np.array([u[i:i + m_] for i in range(n)])
        counts = np.array([
            float(np.sum(np.max(np.abs(templates - templates[i]), axis=1) <= r))
            for i in range(n)
        ])
        return float(np.mean(np.log(counts / n + 1e-12)))

    return phi(m) - phi(m + 1)


def approximate_entropy(
    X: np.ndarray,
    m: int = 2,
    r_scale: float = 0.2,
    max_len: int = 500,
) -> np.ndarray:
    """Approximate entropy (ApEn) per trial and channel.

    O(max_len^2) per time series — significantly slower than all other measures here.
    Lower ApEn = more regular/predictable signal.
    Higher ApEn = more irregular/complex signal.

    m:         template length (embedding dimension).
    r_scale:   tolerance as fraction of each time series' own std.
    max_len:   each time series is truncated to this length for tractability.

    Returns (n_trials, n_channels).
    """
    warnings.warn(
        f'approximate_entropy is O(N^2) per time series (N={max_len}). '
        'Expect slow computation for large datasets.',
        stacklevel=2,
    )
    n_trials, n_channels, _ = X.shape
    X_trunc = X[..., :max_len]
    out = np.zeros((n_trials, n_channels))
    for t in range(n_trials):
        for c in range(n_channels):
            u       = X_trunc[t, c]
            r       = r_scale * float(u.std())
            out[t, c] = _apen_1d(u, m, r)
    return out
