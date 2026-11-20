# src/signal/band_split.py

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Dict, Optional, Tuple

FREQUENCY_BANDS: Dict[str, Tuple[float, float]] = {
    'delta': (0.5, 4.0),
    'theta': (4.0, 8.0),
    'alpha': (8.0, 13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 100.0),
}

def band_split(
    freqs: NDArray[np.floating],
    psd: NDArray[np.floating],
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
) -> dict[str, NDArray[np.floating]]:
    '''Compute mean power per frequency band for each channel.

    Args:
        freqs: Frequency axis of shape (n_freqs,).
        psd:   PSD array of shape (n_channels, n_freqs).
        bands: Mapping of band name to (fmin, fmax) in Hz.
               Defaults to the standard FREQUENCY_BANDS dict.

    Returns:
        Dict mapping each band name to a (n_channels,) array of mean power.

    Example:
        band_powers = band_split(freqs, psd)
        alpha_values = band_powers['alpha']
    '''
    bands = bands or FREQUENCY_BANDS
    result: Dict[str, NDArray[np.floating]] = {}

    for band_name, (fmin, fmax) in bands.items():
        mask = (freqs >= fmin) & (freqs < fmax)
        if mask.any():
            result[band_name] = psd[:, mask].mean(axis=1)
        else:
            result[band_name] = np.zeros(psd.shape[0])

    return result