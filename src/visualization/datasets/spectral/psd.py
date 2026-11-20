# src/visualization/datasets/spectral/psd.py

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from typing import Optional

from src.visualization.core.base_plot import BasePlot
from src.visualization.core.style import apply_style, get_band_colour, get_channel_colours
from src.signal_tools import FREQUENCY_BANDS


class PSDPlot(BasePlot):
    '''Plot Power Spectral Density for one or multiple channels.

    Follows the BasePlot contract: all data is passed at construction time,
    _draw(ax) performs the actual rendering, and plot(ax=None) handles both
    standalone and embedded usage.

    Args:
        freqs:            Frequency axis of shape (n_freqs,).
        psd:              PSD array of shape (n_channels, n_freqs) or (n_freqs,).
        channel_names:    Channel labels. If None, uses 'Ch 0', 'Ch 1', ...
        title:            Figure title.
        freq_range:       (fmin, fmax) to restrict the x-axis.
        average_channels: If True, plot mean ± std across channels instead
                          of individual lines.
        log_power:        If True, plot power in dB (10 * log10).
        shade_bands:      If True, shade standard EEG frequency bands.
        figsize:          Figure size used only in standalone mode.
        dpi:              Figure resolution used only in standalone mode.
    '''

    def __init__(
        self,
        freqs: NDArray[np.floating],
        psd: NDArray[np.floating],
        channel_names: list[str] | None = None,
        title: str = 'Power Spectral Density',
        freq_range: tuple[float, float] | None = None,
        average_channels: bool = False,
        log_power: bool = True,
        shade_bands: bool = True,
        figsize: tuple[float, float] = (12.0, 5.0),
        dpi: int = 100,
    ) -> None:
        super().__init__(figsize=figsize, dpi=dpi)

        psd = np.atleast_2d(psd)
        n_channels = psd.shape[0]

        self.freqs = freqs
        self.psd = psd
        self.channel_names = channel_names or [f'Ch {i}' for i in range(n_channels)]
        self.title = title
        self.freq_range = freq_range
        self.average_channels = average_channels
        self.log_power = log_power
        self.shade_bands = shade_bands

    def _draw(self, ax: Axes) -> None:
        apply_style()

        freqs = self.freqs
        power = 10 * np.log10(self.psd + 1e-12) if self.log_power else self.psd
        ylabel = 'Power (dB)' if self.log_power else 'Power (µV²/Hz)'

        if self.freq_range is not None:
            mask = (freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1])
            freqs  = freqs[mask]
            power  = power[:, mask]

        if self.average_channels:
            mean = power.mean(axis=0)
            std  = power.std(axis=0)
            ax.plot(freqs, mean, color='#4C72B0', linewidth=1.8, label='Mean')
            ax.fill_between(freqs, mean - std, mean + std,
                            alpha=0.25, color='#4C72B0', label='±1 SD')
            ax.legend()
        else:
            colours = get_channel_colours(len(self.channel_names))
            for ch_power, ch_name, colour in zip(power, self.channel_names, colours):
                ax.plot(freqs, ch_power, color=colour, linewidth=1.2,
                        label=ch_name, alpha=0.85)
            if len(self.channel_names) <= 20:
                ax.legend(fontsize=8, ncol=max(1, len(self.channel_names) // 10))

        if self.shade_bands:
            _shade_frequency_bands(ax, freqs)

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel(ylabel)
        ax.set_title(self.title)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _shade_frequency_bands(
    ax: plt.Axes,
    freqs: NDArray[np.floating],
    alpha: float = 0.07,
) -> None:
    '''Add semi-transparent band shading to an existing axes.'''
    fmin_data, fmax_data = freqs[0], freqs[-1]
    for band_name, (fmin, fmax) in FREQUENCY_BANDS.items():
        lo = max(fmin, fmin_data)
        hi = min(fmax, fmax_data)
        if lo >= hi:
            continue
        colour = get_band_colour(band_name)
        ax.axvspan(lo, hi, alpha=alpha, color=colour, label=f'_{band_name}')
        mid = (lo + hi) / 2
        # place label just below the current top of the axes
        ymin, ymax = ax.get_ylim()
        ax.text(mid, ymax, band_name, ha='center', va='bottom',
                fontsize=7, color=colour, alpha=0.8)