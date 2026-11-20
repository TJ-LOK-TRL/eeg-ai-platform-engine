# src/analysis/quality.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.analysis.psd import compute_psd


@dataclass
class QualityReport:
    """Data quality summary for one dataset split (all subjects combined or per-subject)."""
    n_trials:             int
    n_channels:           int
    n_times:              int
    # NaN / Inf
    nan_count:            int
    inf_count:            int
    # Artifact detection
    bad_trial_mask:       np.ndarray   # (n_trials,) bool — peak amplitude > threshold
    bad_channel_mask:     np.ndarray   # (n_channels,) bool — near-zero variance
    amplitude_threshold:  float        # threshold used for bad_trial_mask
    # Class balance
    class_counts:         dict[str, int]
    class_balance:        float        # min/max count ratio; 1.0 = perfectly balanced
    # Amplitude statistics
    channel_variance:     np.ndarray   # (n_channels,) mean variance across trials
    trial_peak_amplitude: np.ndarray   # (n_trials,) max |value| across channels and time

    @property
    def n_bad_trials(self) -> int:
        return int(self.bad_trial_mask.sum())

    @property
    def n_bad_channels(self) -> int:
        return int(self.bad_channel_mask.sum())

    def summary(self) -> str:
        lines = [
            f'Shape:    {self.n_trials} trials x {self.n_channels} channels x {self.n_times} times',
            f'NaN/Inf:  {self.nan_count} NaN, {self.inf_count} Inf',
            f'Trials:   {self.n_bad_trials}/{self.n_trials} flagged (threshold={self.amplitude_threshold:.4g})',
            f'Channels: {self.n_bad_channels}/{self.n_channels} flat',
            f'Classes:  {self.class_counts} (balance={self.class_balance:.2f})',
        ]
        return '\n'.join(lines)


def check_quality(
    X: np.ndarray,
    y: np.ndarray,
    amplitude_threshold: float | None = None,
    flat_channel_ratio: float = 0.01,
) -> QualityReport:
    """Compute a data quality report for an EEG dataset.

    X: (n_trials, n_channels, n_times)
    y: (n_trials,)

    amplitude_threshold:
        Peak |amplitude| above which a trial is flagged as a likely artifact.
        If None, defaults to mean + 3*std of trial peak amplitudes (unit-agnostic).
    flat_channel_ratio:
        Channels with variance < flat_channel_ratio * median_channel_variance are
        flagged as flat/dead.
    """
    n_trials, n_channels, n_times = X.shape

    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())

    # max |value| per trial across all channels and time points
    trial_peak = np.abs(X).max(axis=(-2, -1))  # (n_trials,)

    if amplitude_threshold is None:
        amplitude_threshold = float(trial_peak.mean() + 3.0 * trial_peak.std())

    bad_trial_mask = trial_peak > amplitude_threshold

    # per-channel variance (mean across trials) — flat channels have near-zero variance
    channel_variance = X.var(axis=-1).mean(axis=0)  # (n_channels,)
    median_var       = float(np.median(channel_variance))
    bad_channel_mask = channel_variance < flat_channel_ratio * median_var

    # class distribution
    labels, counts = np.unique(y, return_counts=True)
    class_counts   = {str(lbl): int(cnt) for lbl, cnt in zip(labels, counts)}
    class_balance  = float(counts.min() / counts.max()) if len(counts) > 1 else 1.0

    return QualityReport(
        n_trials=n_trials,
        n_channels=n_channels,
        n_times=n_times,
        nan_count=nan_count,
        inf_count=inf_count,
        bad_trial_mask=bad_trial_mask,
        bad_channel_mask=bad_channel_mask,
        amplitude_threshold=amplitude_threshold,
        class_counts=class_counts,
        class_balance=class_balance,
        channel_variance=channel_variance,
        trial_peak_amplitude=trial_peak,
    )


def channel_snr(
    X: np.ndarray,
    sfreq: float,
    signal_bands: list[tuple[float, float]] | None = None,
    noise_bands:  list[tuple[float, float]] | None = None,
    nperseg: int = 256,
) -> np.ndarray:
    """Estimate SNR per channel as 10*log10(signal_power / noise_power).

    Averages over all trials; returns (n_channels,). Higher is cleaner.

    signal_bands: default alpha+beta (8-30 Hz) — typical motor imagery signal band.
    noise_bands:  default broadband above 45 Hz — electrical noise / muscle artifacts.
                  Automatically adapts to datasets with low sampling frequency.
    """
    if signal_bands is None:
        signal_bands = [(8.0, 30.0)]

    if noise_bands is None:
        nyquist = sfreq / 2.0
        hi      = min(nyquist - 0.5, 100.0)
        if hi > 45.0:
            noise_bands = [(45.0, hi)]
        else:
            # fallback: top 20% of the spectrum when sfreq is low
            noise_bands = [(nyquist * 0.8, hi)]

    result = compute_psd(X, sfreq, nperseg=nperseg)

    def _mean_power(bands: list[tuple[float, float]]) -> np.ndarray:
        parts = []
        for lo, hi in bands:
            mask = (result.freqs >= lo) & (result.freqs <= hi)
            if mask.any():
                parts.append(result.psd[:, :, mask].mean(axis=-1))
        if not parts:
            return np.zeros(X.shape[1])
        return np.stack(parts).mean(axis=0).mean(axis=0)  # mean over bands then trials

    signal_power = _mean_power(signal_bands)   # (n_channels,)
    noise_power  = _mean_power(noise_bands)
    return 10.0 * np.log10(signal_power / (noise_power + 1e-12))
