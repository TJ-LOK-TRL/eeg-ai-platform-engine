# src/visualization/datasets/spectral/spectrogram.py

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from typing import Optional

from src.visualization.core.base_plot import BasePlot
from src.visualization.core.style import apply_style


class SpectrogramPlot(BasePlot):
    '''Time-frequency spectrogram for a single EEG channel.

    Follows the BasePlot contract: all data is passed at construction time,
    _draw(ax) performs the actual rendering, and plot(ax=None) handles both
    standalone and embedded usage.

    Args:
        times:      Time axis of shape (n_times,) in seconds.
        freqs:      Frequency axis of shape (n_freqs,).
        power:      Power matrix of shape (n_freqs, n_times).
        title:      Figure title.
        freq_range: (fmin, fmax) to restrict the y-axis.
        vmin:       Colorbar minimum. None = data minimum.
        vmax:       Colorbar maximum. None = data maximum.
        colormap:   Matplotlib colormap name.
        log_power:  If True, display power in dB.
        show_colorbar: Whether to draw a colorbar. Default True.
        figsize:    Figure size used only in standalone mode.
        dpi:        Figure resolution used only in standalone mode.
    '''

    def __init__(
        self,
        times: NDArray[np.floating],
        freqs: NDArray[np.floating],
        power: NDArray[np.floating],
        title: str = 'Spectrogram',
        freq_range: tuple[float, float] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        colormap: str = 'inferno',
        log_power: bool = True,
        show_colorbar: bool = True,
        figsize: tuple[float, float] = (12.0, 5.0),
        dpi: int = 100,
    ) -> None:
        super().__init__(figsize=figsize, dpi=dpi)
        self.times = times
        self.freqs = freqs
        self.power = power
        self.title = title
        self.freq_range = freq_range
        self.vmin = vmin
        self.vmax = vmax
        self.colormap = colormap
        self.log_power = log_power
        self.show_colorbar = show_colorbar

    def _draw(self, ax: Axes) -> None:
        apply_style()

        data   = 10 * np.log10(self.power + 1e-12) if self.log_power else self.power
        clabel = 'Power (dB)' if self.log_power else 'Power (µV²/Hz)'
        freqs  = self.freqs

        if self.freq_range is not None:
            mask  = (freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1])
            freqs = freqs[mask]
            data  = data[mask, :]

        im = ax.pcolormesh(
            self.times, freqs, data,
            cmap=self.colormap,
            vmin=self.vmin,
            vmax=self.vmax,
            shading='gouraud',
        )

        if self.show_colorbar:
            cbar = ax.get_figure().colorbar(im, ax=ax, pad=0.02)
            cbar.set_label(clabel, fontsize=10)

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title(self.title)