import numpy as np
import mne
from mne.viz.topomap import _GridData
from mne.channels.layout import _find_topomap_coords
from scipy.signal import butter, filtfilt
from numpy.typing import NDArray


def build_topomap_interpolator(
    info: mne.Info,
    grid_size: int = 64,
) -> tuple[_GridData, NDArray, NDArray, NDArray]:
    """Build a reusable MNE-compatible interpolator from EEG electrode positions.

    Uses MNE's internal _GridData which adds extrapolation points around the
    head circle, producing identical results to plot_topomap() but without
    the matplotlib overhead (~0.5ms vs ~22ms per map).

    Parameters
    ----------
    info : mne.Info
        MNE info object containing EEG channel positions.
    grid_size : int
        Resolution of the output square grid (grid_size x grid_size).

    Returns
    -------
    grid_data : _GridData
        MNE interpolator instance (call set_values() to update per map).
    Xi : NDArray, shape (grid_size, grid_size)
        X coordinates of the output grid.
    Yi : NDArray, shape (grid_size, grid_size)
        Y coordinates of the output grid.
    mask_out : NDArray of bool, shape (grid_size, grid_size)
        True where pixels fall outside the head circle (set to 0).
    """
    pos = _find_topomap_coords(info, picks='eeg')

    origin = np.array([0.0, 0.0])
    radii = np.array([0.095, 0.095])  # exact value MNE uses internally

    grid_data = _GridData(
        pos=pos,
        image_interp='cubic',
        extrapolate='head',
        origin=origin,
        radii=radii,
        border='mean',
    )

    # grid covering the head — Y flipped to match matplotlib convention
    xi = np.linspace(-0.095 * 1.05, 0.095 * 1.05, grid_size)
    yi = np.linspace(0.095 * 1.05, -0.095 * 1.05, grid_size)  # flipped
    Xi, Yi = np.meshgrid(xi, yi)
    grid_data.set_locations(Xi, Yi)

    # circular mask using exact MNE radius
    mask_out = np.sqrt(Xi ** 2 + Yi ** 2) > 0.095

    return grid_data, Xi, Yi, mask_out


def fast_topomap(
    values: NDArray,
    grid_data: _GridData,
    Xi: NDArray,
    Yi: NDArray,
    mask_out: NDArray,
) -> NDArray:
    """Interpolate electrode values to a 2D grid using MNE's interpolator.

    Parameters
    ----------
    values : NDArray, shape (n_channels,)
        Scalar value per electrode (e.g. band power).
    grid_data : _GridData
        Interpolator returned by build_topomap_interpolator().
    Xi, Yi : NDArray
        Grid coordinate arrays from build_topomap_interpolator().
    mask_out : NDArray of bool
        Outside-head mask from build_topomap_interpolator().

    Returns
    -------
    NDArray of float32, shape (grid_size, grid_size)
        Normalised topomap (0-1 inside head, 0 outside).
    """
    grid = grid_data.set_values(values.astype(float))()
    grid = np.nan_to_num(grid, nan=0.0)

    inside = ~mask_out
    vmin, vmax = grid[inside].min(), grid[inside].max()
    grid = (grid - vmin) / (vmax - vmin + 1e-8)
    grid[mask_out] = 0.0

    return grid.astype('float32')


def bandpower(
    trial: NDArray,
    sfreq: float,
    fmin: float,
    fmax: float,
) -> NDArray:
    """Compute mean band power across time for each channel.

    Parameters
    ----------
    trial : NDArray, shape (n_channels, n_times)
    sfreq : float
        Sampling frequency in Hz.
    fmin, fmax : float
        Band edges in Hz.

    Returns
    -------
    NDArray, shape (n_channels,)
        Mean squared amplitude in the band.
    """
    b, a = butter(4, [fmin, fmax], btype='band', fs=sfreq)
    return (filtfilt(b, a, trial, axis=-1) ** 2).mean(axis=-1)