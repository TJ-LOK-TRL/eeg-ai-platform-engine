# src/analysis/spatial.py
from __future__ import annotations

import numpy as np

from src.analysis.psd import band_power


def lateralization_index(
    X: np.ndarray,
    sfreq: float,
    left_indices: list[int],
    right_indices: list[int],
    band: tuple[float, float] = (8.0, 30.0),
    nperseg: int = 256,
) -> np.ndarray:
    """(left_power - right_power) / (left_power + right_power) per trial.

    Returns (n_trials,). Range: [-1, 1].
    Positive: left hemisphere more active than right.
    Negative: right hemisphere more active than left.

    For motor imagery: left-hand MI -> right-hemisphere alpha/beta ERD -> negative LI.
    Typical channels: left = [C3, CP3, ...], right = [C4, CP4, ...].
    """
    bp = band_power(X, sfreq, bands={'band': band}, nperseg=nperseg)['band']
    left_pwr  = bp[:, left_indices].mean(axis=-1)   # (n_trials,)
    right_pwr = bp[:, right_indices].mean(axis=-1)
    return (left_pwr - right_pwr) / (left_pwr + right_pwr + 1e-12)


def channel_power_map(
    X: np.ndarray,
    sfreq: float,
    band: tuple[float, float] = (8.0, 30.0),
    nperseg: int = 256,
) -> np.ndarray:
    """Mean band power per channel averaged across trials.

    Returns (n_channels,). Use as input to a topographic visualization.
    """
    bp = band_power(X, sfreq, bands={'band': band}, nperseg=nperseg)
    return bp['band'].mean(axis=0)


def class_power_map(
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    band: tuple[float, float] = (8.0, 30.0),
    nperseg: int = 256,
) -> dict[str, np.ndarray]:
    """Per-class mean band power per channel.

    Returns {label: ndarray (n_channels,)}.
    Useful for spotting which channels discriminate between classes spatially.
    """
    bp = band_power(X, sfreq, bands={'band': band}, nperseg=nperseg)['band']
    out: dict[str, np.ndarray] = {}
    for label in np.unique(y):
        mask = y == label
        out[str(label)] = bp[mask].mean(axis=0)
    return out
