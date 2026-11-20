# src/visualization/datasets/spectral/topomap_plot.py

from __future__ import annotations

from typing import Literal, Optional
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import mne

from src.visualization.core import BasePlot
from src.visualization.core.style import apply_style


class TopomapPlot(BasePlot):
    '''Topomap of scalar values per channel.

    Works standalone or embedded inside any external layout that supplies
    an Axes - a Grid, a subfigure, or plain matplotlib code.

    Args:
        values:         Scalar per channel, shape (n_channels,).
        info:           MNE Info object with channel positions.
        label:          Title drawn above the axes.  Empty string means no title.
        colorbar:       Where to place the colorbar.  'none' disables it.
        colorbar_label: Text label on the colorbar axis.
        vmin:           Colormap lower bound.  None = data minimum.
        vmax:           Colormap upper bound.  None = data maximum.
        colormap:       Matplotlib colormap name.
        figsize:        Figure size used only in standalone mode.
        dpi:            Figure resolution used only in standalone mode.
    '''

    def __init__(
        self,
        values: NDArray[np.floating],
        info: mne.Info,
        label: str = '',
        colorbar: Literal['none', 'side', 'bottom'] = 'none',
        colorbar_label: str = '',
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        colormap: str = 'RdBu_r',
        figsize: tuple[float, float] = (6.0, 6.0),
        dpi: int = 100,
    ) -> None:
        BasePlot.__init__(self, figsize=figsize, dpi=dpi)
        self.values = values
        self.info = info
        self.label = label
        self.colorbar = colorbar
        self.colorbar_label = colorbar_label
        self.vmin = vmin
        self.vmax = vmax
        self.colormap = colormap

    def _plot_single(
        self,
        ax: plt.Axes,
        values: NDArray[np.floating],
        info: mne.Info,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> object:
        im, _ = mne.viz.plot_topomap(
            values, info,
            axes=ax,
            cmap=self.colormap,
            vlim=(vmin, vmax),
            show=False,
        )
        return im

    def _draw(self, ax: Axes) -> None:
        '''Draw topomap into ax.  Called by BasePlot.plot().'''
        apply_style()

        mappable = self._plot_single(ax, self.values, self.info, self.vmin, self.vmax)

        if self.label:
            ax.set_title(self.label, fontsize=10)

        if self.colorbar != 'none':
            loc = 'right' if self.colorbar == 'side' else 'bottom'
            ax.get_figure().colorbar(mappable, ax=ax, location=loc, label=self.colorbar_label)