# src/visualization/core/label_plot.py

from matplotlib.axes import Axes

from src.visualization.core.base_plot import BasePlot


class LabelPlot(BasePlot):
    '''Displays a text label, used as a row header in grids.'''
    def __init__(self, text: str, fontsize: int = 9, figsize=(0.6, 2.5), dpi=100):
        super().__init__(figsize=figsize, dpi=dpi)
        self.text = text
        self.fontsize = fontsize

    def _draw(self, ax: Axes) -> None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, self.text, ha='center', va='center',
                fontsize=self.fontsize, fontweight='bold',
                transform=ax.transAxes, rotation=90)