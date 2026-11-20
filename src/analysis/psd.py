# src/analysis/psd.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch as _welch

BANDS: dict[str, tuple[float, float]] = {
    'delta': (0.5,  4.0),
    'theta': (4.0,  8.0),
    'alpha': (8.0,  13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 45.0),
}


@dataclass
class PSDResult:
    freqs: np.ndarray  # (n_freqs,)
    psd:   np.ndarray  # (n_trials, n_channels, n_freqs) — power in units²/Hz


@dataclass
class ClassPSDResult:
    freqs:     np.ndarray             # (n_freqs,)
    per_class: dict[str, np.ndarray]  # label -> (n_channels, n_freqs) mean PSD


@dataclass
class SpectralAsymmetry:
    freqs:     np.ndarray  # (n_freqs,)
    asymmetry: np.ndarray  # (n_channels, n_freqs) — (A-B)/(A+B), range [-1, 1]
    class_a:   str
    class_b:   str


def compute_psd(X: np.ndarray, sfreq: float, nperseg: int = 256) -> PSDResult:
    """Welch PSD for every trial and channel.

    X: (n_trials, n_channels, n_times)
    """
    n_trials, n_channels, n_times = X.shape
    nperseg = min(nperseg, n_times)
    X_flat  = X.reshape(n_trials * n_channels, n_times)
    freqs, psd_flat = _welch(X_flat, fs=sfreq, nperseg=nperseg, axis=-1)
    return PSDResult(freqs=freqs, psd=psd_flat.reshape(n_trials, n_channels, -1))


def band_power(
    X: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]] = BANDS,
    nperseg: int = 256,
) -> dict[str, np.ndarray]:
    """Mean PSD power per frequency band.

    Returns {band_name: ndarray (n_trials, n_channels)}.
    """
    result = compute_psd(X, sfreq, nperseg=nperseg)
    out: dict[str, np.ndarray] = {}
    for name, (fmin, fmax) in bands.items():
        mask    = (result.freqs >= fmin) & (result.freqs <= fmax)
        out[name] = result.psd[:, :, mask].mean(axis=-1)
    return out


def relative_band_power(
    X: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]] = BANDS,
    total_fmin: float = 0.5,
    total_fmax: float = 50.0,
    nperseg: int = 256,
) -> dict[str, np.ndarray]:
    """Band power as fraction of total power in [total_fmin, total_fmax].

    More robust than raw band_power across subjects with different overall amplitudes.
    Returns {band_name: ndarray (n_trials, n_channels)}.
    """
    result     = compute_psd(X, sfreq, nperseg=nperseg)
    total_mask = (result.freqs >= total_fmin) & (result.freqs <= total_fmax)
    total_pwr  = result.psd[:, :, total_mask].sum(axis=-1)    # (n_trials, n_channels)
    out: dict[str, np.ndarray] = {}
    for name, (fmin, fmax) in bands.items():
        mask    = (result.freqs >= fmin) & (result.freqs <= fmax)
        out[name] = result.psd[:, :, mask].sum(axis=-1) / (total_pwr + 1e-12)
    return out


def band_ratio(
    X: np.ndarray,
    sfreq: float,
    numerator: tuple[float, float],
    denominator: tuple[float, float],
    nperseg: int = 256,
) -> np.ndarray:
    """Power ratio between two frequency bands per trial and channel.

    Returns (n_trials, n_channels).
    Common examples: theta/beta (attention), alpha/beta (relaxation), theta/alpha.
    """
    powers = band_power(
        X, sfreq,
        bands={'num': numerator, 'den': denominator},
        nperseg=nperseg,
    )
    return powers['num'] / (powers['den'] + 1e-12)


def dominant_frequency(
    X: np.ndarray,
    sfreq: float,
    fmin: float = 1.0,
    fmax: float = 40.0,
    nperseg: int = 256,
) -> np.ndarray:
    """Frequency of peak PSD power per trial and channel.

    Returns (n_trials, n_channels).
    """
    result         = compute_psd(X, sfreq, nperseg=nperseg)
    mask           = (result.freqs >= fmin) & (result.freqs <= fmax)
    freqs_in_range = result.freqs[mask]
    peak_idx       = result.psd[:, :, mask].argmax(axis=-1)
    return freqs_in_range[peak_idx]


def class_psd(
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    nperseg: int = 256,
) -> ClassPSDResult:
    """Mean PSD per class label.

    X: (n_trials, n_channels, n_times)
    Returns ClassPSDResult with freqs and per-class mean PSD (n_channels, n_freqs).
    """
    result = compute_psd(X, sfreq, nperseg=nperseg)
    per_class: dict[str, np.ndarray] = {}
    for label in np.unique(y):
        mask = y == label
        per_class[str(label)] = result.psd[mask].mean(axis=0)
    return ClassPSDResult(freqs=result.freqs, per_class=per_class)


def class_spectral_asymmetry(
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    class_a: str | None = None,
    class_b: str | None = None,
    nperseg: int = 256,
) -> SpectralAsymmetry:
    """Normalized spectral difference between two classes: (PSD_a - PSD_b) / (PSD_a + PSD_b).

    Values near +1: frequency dominated by class A.
    Values near -1: frequency dominated by class B.
    For binary datasets class_a and class_b default to the two sorted labels.
    Returns SpectralAsymmetry with asymmetry shape (n_channels, n_freqs).
    """
    cpsd   = class_psd(X, y, sfreq, nperseg=nperseg)
    labels = sorted(cpsd.per_class.keys())

    if class_a is None:
        class_a = labels[0]
    if class_b is None:
        if len(labels) < 2:
            raise ValueError('At least 2 classes required for spectral asymmetry.')
        class_b = labels[1]

    if class_a not in cpsd.per_class:
        raise KeyError(f'class_a={class_a!r} not found. Available: {labels}')
    if class_b not in cpsd.per_class:
        raise KeyError(f'class_b={class_b!r} not found. Available: {labels}')

    psd_a     = cpsd.per_class[class_a]
    psd_b     = cpsd.per_class[class_b]
    asymmetry = (psd_a - psd_b) / (psd_a + psd_b + 1e-12)

    return SpectralAsymmetry(
        freqs=cpsd.freqs, asymmetry=asymmetry,
        class_a=class_a, class_b=class_b,
    )
