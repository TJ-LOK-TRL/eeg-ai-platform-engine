# src/models/nn/blocks/causal_bandpass.py
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy import signal


class CausalBandpass(nn.Module):
    """
    Causal Butterworth band-pass along the last axis, with zero initial state: the same output as
    scipy.signal.lfilter over each trial, computed as an exact FFT convolution with the filter's
    impulse response truncated to the input length.

    Input:  (..., n_times)
    Output: (..., n_times)

    Parameters
    ----------
    low, high : float
        Band edges in Hz, 0 < low < high < sfreq / 2.
    sfreq : float
        Sampling frequency of the input in Hz.
    order : int
        Butterworth order.
    n_times : int | None
        Input length to prepare the filter for. Another length (or None) prepares it at the first
        forward pass of that length.
    """

    def __init__(self, low: float, high: float, sfreq: float, order: int = 5, n_times: Optional[int] = None):
        super().__init__()
        if not 0 < low < high < sfreq / 2:
            raise ValueError(f'Band edges must satisfy 0 < low < high < sfreq / 2 = {sfreq / 2}, '
                             f'got low={low}, high={high}.')
        if order < 1:
            raise ValueError(f'order must be at least 1, got {order}.')
        self.low, self.high, self.sfreq, self.order = low, high, sfreq, order
        self._b, self._a = signal.butter(N=order, Wn=(low, high), btype='bandpass', fs=sfreq)
        # rFFT of the impulse response for the current input length, computed on CPU so every
        # device multiplies by the same values. A buffer, so it moves with the module.
        self.register_buffer('spectrum', torch.empty(0, dtype=torch.complex64), persistent=False)
        if n_times is not None:
            self._prepare(n_times)

    def impulse_response(self, n_times: int) -> np.ndarray:
        """The first n_times samples of the filter's impulse response."""
        impulse = np.zeros(n_times)
        impulse[0] = 1.0
        return signal.lfilter(self._b, self._a, impulse)

    def _prepare(self, n_times: int) -> None:
        h = torch.tensor(self.impulse_response(n_times), dtype=torch.float32)
        self.spectrum = torch.fft.rfft(h, n=2 * n_times).to(self.spectrum.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_times = x.shape[-1]
        if self.spectrum.shape[-1] != n_times + 1:  # rFFT of length 2 * n_times has n_times + 1 bins
            self._prepare(n_times)
        n_fft = 2 * n_times  # no circular wrap-around for a length n_times response
        y = torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * self.spectrum, n=n_fft)
        return y[..., :n_times]

    def extra_repr(self) -> str:
        return f'low={self.low}, high={self.high}, sfreq={self.sfreq}, order={self.order}'
