# src/analysis/erds.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import stft as _stft

from src.analysis.psd import BANDS, band_power


@dataclass
class ERDSResult:
    """ERD/ERS per trial and channel for each frequency band."""
    erds:            dict[str, np.ndarray]  # band -> (n_trials, n_channels) in %
    reference_power: dict[str, np.ndarray]  # band -> (n_trials, n_channels)
    active_power:    dict[str, np.ndarray]  # band -> (n_trials, n_channels)
    bands:           dict[str, tuple[float, float]]


@dataclass
class ERSPResult:
    """Event-Related Spectral Perturbation: time-varying power relative to baseline."""
    freqs: np.ndarray  # (n_freqs,)
    times: np.ndarray  # (n_times_stft,) in seconds
    ersp:  np.ndarray  # (n_trials, n_channels, n_freqs, n_times_stft)


def compute_erds(
    X: np.ndarray,
    sfreq: float,
    baseline: tuple[float, float],
    active: tuple[float, float],
    bands: dict[str, tuple[float, float]] = BANDS,
    nperseg: int | None = None,
) -> ERDSResult:
    """Event-Related Desynchronization / Synchronization per band.

    ERD/ERS% = (active_power - baseline_power) / baseline_power * 100

    Negative: power decrease relative to baseline (desynchronization = ERD).
    Positive: power increase relative to baseline (synchronization = ERS).

    X:        (n_trials, n_channels, n_times)
    baseline: (start_sec, end_sec) reference window within each trial.
    active:   (start_sec, end_sec) activity window within each trial.
    """
    n_trials, n_channels, n_times = X.shape

    ref_start = int(baseline[0] * sfreq)
    ref_end   = min(int(baseline[1] * sfreq), n_times)
    act_start = int(active[0] * sfreq)
    act_end   = min(int(active[1] * sfreq), n_times)

    X_ref    = X[:, :, ref_start:ref_end]
    X_active = X[:, :, act_start:act_end]

    ref_len = X_ref.shape[-1]
    act_len = X_active.shape[-1]

    if ref_len < 4:
        raise ValueError(f'Baseline window too short ({ref_len} samples). Increase baseline interval.')
    if act_len < 4:
        raise ValueError(f'Active window too short ({act_len} samples). Increase active interval.')

    seg = nperseg if nperseg is not None else min(min(ref_len, act_len), 256)

    ref_pwr = band_power(X_ref,    sfreq, bands=bands, nperseg=seg)
    act_pwr = band_power(X_active, sfreq, bands=bands, nperseg=seg)

    erds_pct: dict[str, np.ndarray] = {}
    for band in bands:
        R = ref_pwr[band]
        A = act_pwr[band]
        erds_pct[band] = (A - R) / (R + 1e-12) * 100.0

    return ERDSResult(erds=erds_pct, reference_power=ref_pwr, active_power=act_pwr, bands=bands)


def erds_per_class(
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    baseline: tuple[float, float],
    active: tuple[float, float],
    bands: dict[str, tuple[float, float]] = BANDS,
    nperseg: int | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Mean ERD/ERS per class, per band, per channel.

    Returns {class_label: {band: ndarray (n_channels,)}}.
    Useful for checking whether MI produces expected contralateral ERD patterns.
    """
    result = compute_erds(X, sfreq, baseline, active, bands=bands, nperseg=nperseg)
    out: dict[str, dict[str, np.ndarray]] = {}
    for label in np.unique(y):
        mask = y == label
        out[str(label)] = {
            band: result.erds[band][mask].mean(axis=0)
            for band in bands
        }
    return out


def compute_ersp(
    X: np.ndarray,
    sfreq: float,
    baseline: tuple[float, float],
    nperseg: int = 64,
    noverlap: int | None = None,
    mode: Literal['percent', 'ratio', 'zscore'] = 'percent',
) -> ERSPResult:
    """Event-Related Spectral Perturbation: time-frequency power relative to baseline.

    Computes STFT for each trial and channel, then normalises against the baseline window.

    mode:
      'percent' — (A - R) / R * 100
      'ratio'   — A / R
      'zscore'  — (A - R) / std_R   (std computed across baseline time bins)

    X:        (n_trials, n_channels, n_times)
    baseline: (start_sec, end_sec) used to compute the reference PSD at each frequency.
    Returns ERSPResult with ersp shape (n_trials, n_channels, n_freqs, n_times_stft).
    """
    n_trials, n_channels, n_times = X.shape
    hop     = noverlap if noverlap is not None else nperseg // 2
    nperseg = min(nperseg, n_times)

    freqs_out: np.ndarray | None = None
    times_out: np.ndarray | None = None
    power_all: list[np.ndarray] = []

    for t in range(n_trials):
        trial_power: list[np.ndarray] = []
        for c in range(n_channels):
            freqs, times, Zxx = _stft(X[t, c], fs=sfreq, nperseg=nperseg, noverlap=hop)
            pwr = np.abs(Zxx) ** 2
            trial_power.append(pwr)
            if freqs_out is None:
                freqs_out = freqs
                times_out = times
        power_all.append(np.stack(trial_power))

    power = np.stack(power_all)   # (n_trials, n_channels, n_freqs, n_times_stft)
    assert freqs_out is not None and times_out is not None

    ref_mask = (times_out >= baseline[0]) & (times_out <= baseline[1])
    if not ref_mask.any():
        raise ValueError(
            f'No STFT time bins fall within baseline ({baseline[0]}, {baseline[1]}) s. '
            f'STFT time range: ({times_out[0]:.3f}, {times_out[-1]:.3f}) s.'
        )

    ref_power = power[:, :, :, ref_mask]        # (n_trials, n_channels, n_freqs, n_ref_bins)
    R_mean    = ref_power.mean(axis=(0, 3))     # (n_channels, n_freqs)
    R_std     = ref_power.std(axis=(0, 3))

    R_mean = R_mean[np.newaxis, :, :, np.newaxis]
    R_std  = R_std [np.newaxis, :, :, np.newaxis]

    if mode == 'percent':
        ersp = (power - R_mean) / (R_mean + 1e-12) * 100.0
    elif mode == 'ratio':
        ersp = power / (R_mean + 1e-12)
    else:  # zscore
        ersp = (power - R_mean) / (R_std + 1e-12)

    return ERSPResult(freqs=freqs_out, times=times_out, ersp=ersp)
