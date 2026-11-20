# src/signal/time_split.py

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import List, Tuple


def time_split(
    times: NDArray[np.floating],
    data: NDArray[np.floating],
    points: List[float],
) -> List[Tuple[float, NDArray[np.floating]]]:
    '''Snap requested time points to the nearest available sample.

    Each requested time is resolved to the closest index in the times array,
    and the corresponding column of data is returned alongside the snapped
    time value.

    Args:
        times:  Time axis of shape (n_times,) in seconds.
        data:   EEG data of shape (n_channels, n_times).
        points: Requested time points in seconds.

    Returns:
        List of (snapped_time, channel_values) tuples, one per requested point.
        snapped_time is the actual sample time (float).
        channel_values has shape (n_channels,).

    Example:
        slices = time_split(times, data, points=[1.0, 2.0, 3.0])
        plots = [TopomapPlot(values=v, info=info, label=f't = {t:.2f} s')
                 for t, v in slices]
    '''
    result: List[Tuple[float, NDArray[np.floating]]] = []

    for t in points:
        idx = int(np.argmin(np.abs(times - t)))
        snapped_time = float(times[idx])
        result.append((snapped_time, data[:, idx]))

    return result