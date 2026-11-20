# src/preprocessing/transforms/causal_filtering.py
from typing import Optional

import numpy as np
from scipy import signal

from src.preprocessing.base_preprocessor import BasePreprocessor


class CausalBandpassFilter(BasePreprocessor):
    """
    Causal Butterworth filter along time (scipy lfilter, zero initial state), so every output
    sample depends only on the input up to it. l_freq of 0 or None gives a low-pass and h_freq of
    None (or at Nyquist) a high-pass. Computed in float64; the output keeps the input's dtype.
    """

    def __init__(self, sfreq: float, l_freq: Optional[float], h_freq: Optional[float], order: int = 3):
        nyquist = sfreq / 2.0
        low = l_freq if l_freq else None
        high = h_freq if h_freq is not None and h_freq < nyquist else None
        if low is None and high is None:
            raise ValueError('CausalBandpassFilter needs l_freq > 0 or h_freq below Nyquist.')
        if low is not None and high is not None and not low < high:
            raise ValueError(f'l_freq must be below h_freq, got {l_freq} and {h_freq}.')
        self.sfreq, self.l_freq, self.h_freq, self.order = sfreq, l_freq, h_freq, order
        if low is None:
            self._b, self._a = signal.butter(order, high / nyquist, btype='lowpass')
        elif high is None:
            self._b, self._a = signal.butter(order, low / nyquist, btype='highpass')
        else:
            self._b, self._a = signal.butter(order, [low / nyquist, high / nyquist], btype='bandpass')

    def fit(self, X: np.ndarray) -> 'CausalBandpassFilter':
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return signal.lfilter(self._b, self._a, X.astype(np.float64, copy=False), axis=-1).astype(X.dtype, copy=False)

    def __repr__(self) -> str:
        return (f'CausalBandpassFilter(sfreq={self.sfreq}, l_freq={self.l_freq}, h_freq={self.h_freq}, '
                f'order={self.order})')
