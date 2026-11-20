# src/analysis/topomap.py
from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
from mne.channels.layout import _find_topomap_coords
from mne.io import BaseRaw

from src.analysis.psd import band_power
from src.analysis.temporal import rms


@dataclass
class ChannelLayout:
    """2D scalp positions, independent of any plotting library.

    pos uses the same normalised head coordinates MNE derives from the montage
    (origin at Cz, radius ~0.095) — any engine (matplotlib/MNE, JS/D3, WebGL, ...)
    can place electrodes consistently from this without re-deriving a montage.
    """
    ch_names: list[str]
    pos:      np.ndarray  # (n_channels, 2)


@dataclass
class TopomapSeries:
    """Per-channel scalar values over a sequence of time windows.

    One row of `values` per window — feed frame by frame to any engine to animate.
    """
    layout:   ChannelLayout
    t_starts: np.ndarray            # (n_frames,) seconds
    t_ends:   np.ndarray            # (n_frames,) seconds
    values:   np.ndarray            # (n_frames, n_channels)
    band:     tuple[float, float] | None  # None means RMS amplitude, not band power


def channel_layout(raw: BaseRaw) -> ChannelLayout:
    """EEG channel names and 2D positions for `raw`, in raw's channel order.

    Use this once per recording; pos lines up with the channel axis returned
    by topomap_values() / topomap_animation() below.
    """
    picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    if len(picks) == 0:
        raise ValueError('No EEG channels with positions found in raw.info.')

    pos      = _find_topomap_coords(raw.info, picks=picks)
    ch_names = [raw.info['ch_names'][i] for i in picks]
    return ChannelLayout(ch_names=ch_names, pos=pos)


def topomap_values(
    raw: BaseRaw,
    t: tuple[float, float],
    band: tuple[float, float] | None = None,
    nperseg: int = 256,
) -> np.ndarray:
    """Per-channel scalar for a single time window — one topomap frame.

    t:    (t_start, t_end) in seconds, relative to raw.times[0].
    band: if given, mean Welch power (fmin, fmax) in Hz; otherwise RMS amplitude.
    Returns (n_channels,), aligned with channel_layout(raw).ch_names.
    """
    t_start, t_end = t
    if t_end <= t_start:
        raise ValueError(f'Empty window t={t!r}.')

    picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    start, stop = raw.time_as_index([t_start, t_end], use_rounding=True)
    stop = min(int(stop), raw.n_times)
    if stop <= start:
        raise ValueError(f'Window t={t!r} falls outside raw span (0, {raw.times[-1]:.3f}) s.')

    data, _ = raw[picks, start:stop]  # (n_channels, n_samples)

    if band is None:
        return rms(data)

    bp = band_power(data[np.newaxis], raw.info['sfreq'], bands={'band': band}, nperseg=nperseg)
    return bp['band'][0]


def topomap_animation(
    raw: BaseRaw,
    t_range: tuple[float, float] | None = None,
    window: float = 1.0,
    step: float | None = None,
    band: tuple[float, float] | None = None,
    nperseg: int = 256,
) -> TopomapSeries:
    """Sliding-window topomap frames across time — feed to any engine to animate.

    t_range: (start, end) seconds to cover; defaults to the whole recording.
              e.g. t_range=(0, 5.0) covers second 0 to second 5.
    window:   width of each frame in seconds.
    step:     hop between frame starts in seconds; defaults to `window` (no overlap).
    band:     if given, mean Welch power per frame; otherwise RMS amplitude.
    """
    t_start_full, t_end_full = (0.0, raw.times[-1]) if t_range is None else t_range
    step = window if step is None else step

    if window <= 0:
        raise ValueError(f'window must be > 0, got {window}.')
    if step <= 0:
        raise ValueError(f'step must be > 0, got {step}.')
    if t_end_full <= t_start_full:
        raise ValueError(f'Empty t_range={t_range!r}.')

    layout = channel_layout(raw)

    t_starts = np.arange(t_start_full, t_end_full - window + 1e-9, step)
    if t_starts.size == 0:
        t_starts = np.array([t_start_full])
    t_ends = t_starts + window

    frames = np.stack([
        topomap_values(raw, (s, e), band=band, nperseg=nperseg)
        for s, e in zip(t_starts, t_ends)
    ])

    return TopomapSeries(
        layout=layout, t_starts=t_starts, t_ends=t_ends, values=frames, band=band,
    )
