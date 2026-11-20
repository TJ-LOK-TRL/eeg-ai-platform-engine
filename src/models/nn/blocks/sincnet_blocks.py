# src/models/nn/blocks/sincnet_blocks.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SincFilter(nn.Module):
    """
    Learnable bandpass sinc filters (Ravanelli & Bengio 2018) adapted for EEG.
    Each filter is parametrised by low and high cutoff frequencies -
    enforces bandpass structure by construction.

    Input:  (batch, 1, n_times)
    Output: (batch, n_filters, n_times)
    """

    def __init__(
        self,
        n_filters:   int,
        kernel_size: int,
        sfreq:       float,
        f_min:       float = 1.0,
        f_max:       float = 45.0,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, 'kernel_size must be odd for symmetric filters'

        self.n_filters   = n_filters
        self.kernel_size = kernel_size
        self.sfreq       = sfreq
        self.f_min       = f_min
        self.f_max       = f_max

        # initialise filter banks uniformly spaced in frequency
        f_low_init:  np.ndarray = np.linspace(f_min, f_max - 1.0, n_filters)
        f_high_init: np.ndarray = f_low_init + 1.0

        self.f_low:  nn.Parameter = nn.Parameter(torch.FloatTensor(f_low_init))
        self.f_high: nn.Parameter = nn.Parameter(torch.FloatTensor(f_high_init))

        # Hamming window - fixed, not learned
        n:      torch.Tensor = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1).float()
        window: torch.Tensor = 0.54 - 0.46 * torch.cos(2 * np.pi * n / kernel_size)
        self.register_buffer('window', window)
        self.register_buffer('n', n)

    def _lowpass(self, freq: torch.Tensor) -> torch.Tensor:
        """Windowed sinc low-pass prototype at cutoff `freq` (Hz).

        h[n] = 2*freq * sinc(2*pi*freq*n), per Ravanelli & Bengio (2018) eq. 4
        - the 2*freq factor is the low-pass filter's own amplitude
        normalisation (unit DC gain) and must multiply each cutoff's sinc
        term before the two are subtracted to form the band-pass filter.

        Uses torch.sinc (sin(pi*x)/(pi*x), sinc(0)=1) instead of a manual
        torch.where(x == 0, ...) formulation: torch.where computes gradients
        for both branches, so the untaken sin(pi*x)/(pi*x) branch produces a
        NaN gradient at x == 0 (which the kernel's center tap always hits),
        corrupting f_low/f_high on the very first backward pass.
        """
        freq = freq.unsqueeze(1)                            # (n_filters, 1)
        x:   torch.Tensor = 2 * freq * self.n / self.sfreq # (n_filters, kernel_size)
        out: torch.Tensor = 2 * freq * torch.sinc(x)
        return out * self.window                            # (n_filters, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_low:  torch.Tensor = torch.clamp(self.f_low.abs(),  min=self.f_min, max=self.f_max - 1.0)
        f_high: torch.Tensor = torch.clamp(self.f_high.abs(), min=self.f_min + 1.0, max=self.f_max)
        # garante f_high > f_low com margem de 1Hz
        f_high = torch.maximum(f_high, f_low + 1.0)

        filters: torch.Tensor = (
            self._lowpass(f_high) - self._lowpass(f_low)
        ).unsqueeze(1)

        return F.conv1d(x, filters, padding=self.kernel_size // 2)