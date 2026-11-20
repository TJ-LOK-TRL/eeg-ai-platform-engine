# src/analysis/temporal.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HjorthParams:
    """Hjorth complexity parameters per trial and channel."""
    activity:   np.ndarray  # (n_trials, n_channels) — signal variance (power)
    mobility:   np.ndarray  # (n_trials, n_channels) — sqrt(var(dx)/var(x))
    complexity: np.ndarray  # (n_trials, n_channels) — mobility(dx)/mobility(x)


def hjorth(X: np.ndarray) -> HjorthParams:
    """Hjorth complexity parameters for each trial and channel.

    X: (n_trials, n_channels, n_times)

    activity:   overall signal power; equivalent to variance.
    mobility:   mean frequency estimate; higher = more high-frequency content.
    complexity: how much the frequency content changes; higher = more complex waveform.
    """
    dx  = np.diff(X, axis=-1)
    ddx = np.diff(dx,  axis=-1)

    var_x   = X.var(axis=-1)
    var_dx  = dx.var(axis=-1)
    var_ddx = ddx.var(axis=-1)

    mob_x      = np.sqrt(var_dx  / (var_x  + 1e-12))
    mob_dx     = np.sqrt(var_ddx / (var_dx + 1e-12))
    complexity = mob_dx / (mob_x + 1e-12)

    return HjorthParams(activity=var_x, mobility=mob_x, complexity=complexity)


def rms(X: np.ndarray) -> np.ndarray:
    """Root mean square amplitude per trial and channel.

    Returns (n_trials, n_channels). Reflects overall signal energy.
    """
    return np.sqrt((X ** 2).mean(axis=-1))


def peak_to_peak(X: np.ndarray) -> np.ndarray:
    """Peak-to-peak amplitude per trial and channel.

    Returns (n_trials, n_channels). High values often indicate artifacts.
    """
    return X.max(axis=-1) - X.min(axis=-1)


def zero_crossing_rate(X: np.ndarray) -> np.ndarray:
    """Zero-crossing rate per trial and channel (crossings per sample).

    Returns (n_trials, n_channels). Higher = more high-frequency content.
    """
    signs     = np.sign(X)
    crossings = (signs[..., 1:] != signs[..., :-1]).sum(axis=-1)
    return crossings / (X.shape[-1] - 1)


def waveform_length(X: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Sum of absolute first differences per trial and channel.

    normalize: if True, divides by (n_times - 1) to give average absolute change per sample.
    Returns (n_trials, n_channels). Captures both amplitude changes and frequency content.
    """
    wl = np.abs(np.diff(X, axis=-1)).sum(axis=-1)
    if normalize:
        wl = wl / (X.shape[-1] - 1)
    return wl


def erp(
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    """Event-Related Potential: mean time-locked response per class.

    Returns {label: ndarray (n_channels, n_times)}.
    Reveals class-specific time-domain patterns. For MI this is typically flat
    (MI has no strong ERP); a non-flat ERP suggests evoked rather than induced activity.
    """
    out: dict[str, np.ndarray] = {}
    for label in np.unique(y):
        mask = y == label
        out[str(label)] = X[mask].mean(axis=0)
    return out
