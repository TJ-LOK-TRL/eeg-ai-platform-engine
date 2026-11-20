from __future__ import annotations

import numpy as np
from typing import Optional, List, Tuple
from matplotlib.axes import Axes

from src.visualization.core.base_plot import BasePlot

class Grid(BasePlot):
    '''Layout manager to arrange multiple BasePlot objects in a grid.

    Calculates the necessary rows and columns, creates subplots, and 
    orchestrates the drawing of each plot into its respective Axes.
    '''

    def __init__(
        self,
        plots: List[BasePlot],
        n_cols: Optional[int] = None,
        width_ratios: Optional[List[float]] = None,
        figsize: Tuple[float, float] = (6,6),
        dpi: int = 100,
    ) -> None:
        self.plots = plots
        n_plots = len(plots)

        # Layout logic
        self.n_cols = n_cols if n_cols is not None else int(np.ceil(np.sqrt(n_plots)))
        self.n_rows = int(np.ceil(n_plots / self.n_cols))
        self.width_ratios = width_ratios

        super().__init__(figsize=figsize, dpi=dpi)

    def _draw(self, ax: Axes) -> None:
        '''
        Subdivides the provided Axes into a sub-grid and draws each plot.
        This is what enables nesting (Grid inside Grid).
        '''
        fig = ax.figure

        gs = ax.get_subplotspec().subgridspec(
            self.n_rows, 
            self.n_cols, 
            width_ratios=self.width_ratios
        )

        ax.set_axis_off()

        for i, plot_obj in enumerate(self.plots):
            r, c = divmod(i, self.n_cols)
            sub_ax = fig.add_subplot(gs[r, c])
            plot_obj.plot(ax=sub_ax)