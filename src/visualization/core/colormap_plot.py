from typing import Literal, Tuple

from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from src.visualization.core.base_plot import BasePlot


class ColorbarPlot(BasePlot):
    '''Global colorbar that doesn't need a parent plot.
    
    Creates a synthetic mappable to represent a scale.
    '''
    def __init__(
        self,
        vmin: float,
        vmax: float,
        colormap: str = 'RdBu_r',
        label: str = '',
        orientation: Literal['vertical', 'horizontal'] = 'vertical',
        figsize: Tuple[float, float] = (1.0, 4.0),
    ) -> None:
        super().__init__(figsize=figsize)
        self.vmin = vmin
        self.vmax = vmax
        self.colormap = colormap
        self.label = label
        self.orientation = orientation

    def _draw(self, ax: Axes) -> None:
        norm = plt.Normalize(vmin=self.vmin, vmax=self.vmax)
        sm = plt.cm.ScalarMappable(cmap=self.colormap, norm=norm)
        
        ax.get_figure().colorbar(
            sm, 
            cax=ax, 
            orientation=self.orientation, 
            label=self.label
        )