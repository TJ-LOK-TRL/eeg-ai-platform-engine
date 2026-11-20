# src/visualization/datasets/channel_map_plot.py

from __future__ import annotations

from typing import Optional
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import mne

from src.visualization.core import BasePlot
from src.visualization.core.style import apply_style


class ChannelMapPlot(BasePlot):
    '''Topomap showing only channel locations (no signal data).

    Args:
        info:       MNE Info object with channel positions.
        label:      Title drawn above the axes. Empty string = no title.
        show_names: Whether to draw channel name labels.
        highlight:  List of channel names to highlight (drawn in red).
        figsize:    Figure size used only in standalone mode.
        dpi:        Figure resolution used only in standalone mode.
    '''

    def __init__(
        self,
        info: mne.Info,
        label: str = 'Channel locations',
        show_names: bool = True,
        highlight: Optional[list[str]] = None,
        figsize: tuple[float, float] = (6.0, 6.0),
        dpi: int = 100,
    ) -> None:
        BasePlot.__init__(self, figsize=figsize, dpi=dpi)
        self.info = info
        self.label = label
        self.show_names = show_names
        self.highlight = highlight or []

    def _draw(self, ax: Axes) -> None:
        apply_style()

        mne.viz.plot_sensors(
            self.info,
            kind='topomap',
            ch_type='eeg',
            title=self.label,
            show_names=self.show_names,
            ch_groups=None,
            axes=ax,
            show=False,
        )

        if self.highlight:
            self._draw_highlights(ax)

    def _draw_highlights(self, ax: Axes) -> None:
        '''Circle highlighted channels in red, matching plot_sensors scale.'''
        pos = mne.channels.layout._find_topomap_coords(
            self.info, picks='eeg'
        )
        ch_names = [self.info['ch_names'][i] for i in mne.pick_types(self.info, eeg=True)]

        for i, name in enumerate(ch_names):
            if name in self.highlight:
                ax.plot(
                    *pos[i],
                    'o',
                    markersize=12,
                    markerfacecolor='none',
                    markeredgecolor='red',
                    markeredgewidth=1.5,
                    zorder=5,
                )