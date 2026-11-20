# src/visualization/core/base_plot.py

from __future__ import annotations
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Optional

class BasePlot(ABC):
    '''Base class for all plot types.

    Supports two usage modes without any change to the public interface:

    Standalone — caller does not provide an Axes, so this class creates its
    own Figure and returns it:
        fig = MyPlot(...).plot()

    Embedded — any external layout (Grid, subfigure, raw matplotlib code, ...)
    creates the Figure and passes the target Axes in.  This class draws into
    that Axes and returns the Figure that already owns it:
        fig, axes = plt.subplots(1, 3)
        MyPlot(...).plot(ax=axes[0])
        MyPlot(...).plot(ax=axes[1])
    '''

    def __init__(
        self,
        figsize: tuple[float, float] = (6.0, 6.0),
        dpi: int = 100,
    ) -> None:
        self.figsize = figsize
        self.dpi = dpi

    def _resolve_axes(self, ax: Optional[Axes]) -> tuple[Figure, Axes]:
        '''Return (figure, axes), creating a new Figure only when needed.

        When ax is None a standalone Figure is created and owned by this call.
        When ax is provided its parent Figure is reused — nothing is created.
        '''
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        else:
            fig = ax.figure
        return fig, ax

    @abstractmethod
    def _draw(self, ax: Axes) -> None:
        '''Override in subclasses to draw into the provided Axes.'''
        pass

    def plot(self, ax: Optional[Axes] = None) -> Figure:
        '''Draw the plot and return its Figure.

        Args:
            ax: Target Axes.  Pass None (default) for standalone use or supply
                an existing Axes to embed this plot inside a larger layout.

        Returns:
            The Figure that contains the drawn plot.
        '''
        fig, ax = self._resolve_axes(ax)
        self._draw(ax)
        return fig