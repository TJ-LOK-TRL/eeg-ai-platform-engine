# src/preprocessing/transforms/cwt_spectrogram.py

"""
EEGToCWTSpectrogramRGB
----------------------
Converts raw EEG trials into 3-channel (RGB) scalogram images using
Continuous Wavelet Transform (CWT) instead of STFT.

CWT advantage over STFT:
    - Adaptive time-frequency resolution (wide windows for low freq, narrow for high)
    - Richer visual structure — curves and multi-scale patterns
    - Better suited for alpha/beta MI patterns (~8-30 Hz)

Pipeline per trial:
    (n_channels, n_times)
        → CWT per channel       →  (n_channels, n_scales, n_times)
        → band extraction       →  3 frequency bands (alpha | beta | gamma)
        → spatial sum           →  (3, n_scales_per_band, n_times)
        → resize                →  (3, img_size, img_size)
        → normalise [0, 1]      →  RGB image

Usage
-----
    transformer = EEGToCWTSpectrogramRGB(sfreq=128.0, img_size=64)
    X_imgs = transformer.transform(X)   # X: (n_trials, n_channels, n_times)
    # X_imgs: (n_trials, 3, 64, 64)  float32 in [0, 1]

    # With channel selection (recommended for motor imagery — C3/C4 area):
    transformer = EEGToCWTSpectrogramRGB(
        sfreq=128.0, img_size=64,
        channel_indices=[6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17],
    )
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pywt
from scipy.ndimage import zoom


class EEGToCWTSpectrogramRGB:
    """
    Transform raw EEG trials → RGB scalogram images via CWT.

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz.
    img_size : int
        Output image spatial size (img_size × img_size). Default 64.
    wavelet : str
        PyWavelets CWT wavelet. 'morl' (Morlet) is standard for EEG.
    n_scales : int
        Number of CWT scales (frequency resolution). Default 64.
    fmin : float
        Minimum frequency of interest in Hz. Default 4.0.
    fmax : float
        Maximum frequency of interest in Hz. Default 40.0.
    bands : list of (float, float) | None
        Three frequency bands mapped to R, G, B.
        None → [(8, 13), (13, 30), (30, 40)]  alpha, beta, gamma.
    channel_indices : list[int] | None
        Subset of channels to use. None → all channels.
    log_power : bool
        Apply log1p to CWT power. Default True.
    """

    def __init__(
        self,
        sfreq:           float,
        img_size:        int                              = 64,
        wavelet:         str                              = 'morl',
        n_scales:        int                              = 64,
        fmin:            float                            = 4.0,
        fmax:            float                            = 40.0,
        bands:           Optional[List[Tuple[float, float]]] = None,
        channel_indices: Optional[List[int]]              = None,
        log_power:       bool                             = True,
    ):
        self.sfreq           = sfreq
        self.img_size        = img_size
        self.wavelet         = wavelet
        self.channel_indices = channel_indices
        self.log_power       = log_power
        self.bands           = bands or [(8.0, 13.0), (13.0, 30.0), (30.0, 40.0)]

        assert len(self.bands) == 3, "Exactly 3 bands required (R, G, B)."

        # precompute scales from frequencies (logarithmic spacing)
        # pywt.scale2frequency(wavelet, scale) * sfreq = freq
        # → scale = pywt.central_frequency(wavelet) * sfreq / freq
        central_freq  = pywt.central_frequency(wavelet)
        freqs_target  = np.geomspace(fmin, fmax, num=n_scales)
        self._scales  = central_freq * sfreq / freqs_target  # high freq → small scale
        self._freqs   = freqs_target  # (n_scales,) Hz, ascending

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_times)

        Returns
        -------
        images : np.ndarray, shape (n_trials, 3, img_size, img_size), float32 in [0, 1]
        """
        n_trials = X.shape[0]
        out = np.empty((n_trials, 3, self.img_size, self.img_size), dtype=np.float32)
        for i in range(n_trials):
            out[i] = self._trial_to_rgb(X[i])
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Alias for sklearn-style pipelines."""
        return self.transform(X)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _trial_to_rgb(self, trial: np.ndarray) -> np.ndarray:
        """trial: (n_channels, n_times) → image: (3, img_size, img_size)"""

        if self.channel_indices is not None:
            trial = trial[self.channel_indices, :]       # (k, n_times)

        # CWT per channel → (n_ch, n_scales, n_times)
        power_all = []
        for ch in range(trial.shape[0]):
            coeffs, _ = pywt.cwt(trial[ch], self._scales, self.wavelet,
                                 sampling_period=1.0 / self.sfreq)
            power_all.append(np.abs(coeffs) ** 2)        # (n_scales, n_times)

        power = np.stack(power_all, axis=0)              # (n_ch, n_scales, n_times)

        if self.log_power:
            power = np.log1p(power)

        # sum across channels — preserves spatial contrast between active/inactive
        power_sum = power.sum(axis=0)                    # (n_scales, n_times)

        # extract one map per band, resize to img_size × img_size
        channels = []
        for (f_low, f_high) in self.bands:
            band_mask = (self._freqs >= f_low) & (self._freqs < f_high)
            band_map  = power_sum[band_mask, :]          # (n_band_scales, n_times)

            if band_map.shape[0] == 0:
                band_map = np.zeros((1, power_sum.shape[1]), dtype=np.float32)

            band_img = self._resize(band_map, self.img_size, self.img_size)
            channels.append(band_img)

        rgb = np.stack(channels, axis=0).astype(np.float32)
        rgb = self._normalise(rgb)
        return rgb

    @staticmethod
    def _resize(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        h, w   = arr.shape
        zoom_h = target_h / h
        zoom_w = target_w / w
        return zoom(arr, (zoom_h, zoom_w), order=1)

    @staticmethod
    def _normalise(rgb: np.ndarray) -> np.ndarray:
        out = np.empty_like(rgb)
        for c in range(rgb.shape[0]):
            ch   = rgb[c]
            vmin = ch.min()
            vmax = ch.max()
            out[c] = (ch - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(ch)
        return out


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import time

    sfreq    = 128.0
    n_trials = 20
    n_ch     = 11
    n_times  = int(4.0 * sfreq)

    rng = np.random.default_rng(42)
    X   = rng.standard_normal((n_trials, n_ch, n_times)).astype('float32')

    transformer = EEGToCWTSpectrogramRGB(sfreq=sfreq, img_size=64,
                                          channel_indices=list(range(n_ch)))

    t0      = time.perf_counter()
    images  = transformer.transform(X)
    elapsed = time.perf_counter() - t0

    print(f'Input  : {X.shape}')
    print(f'Output : {images.shape}')
    print(f'Range  : [{images.min():.3f}, {images.max():.3f}]')
    print(f'Time   : {elapsed:.2f}s  ({elapsed/n_trials*1000:.1f} ms/trial)')
    print('OK')