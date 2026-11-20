# src/preprocessing/transforms/spectrogram.py
"""
EEGToSpectrogramRGB
-------------------
Converts raw EEG trials into 3-channel (RGB) spectrogram images suitable
for 2D CNN classification.

Pipeline per trial:
    (n_channels, n_times)
        → STFT per channel  →  (n_channels, n_freqs, n_frames)
        → band power         →  3 bands  (delta/theta | alpha | beta/gamma)
        → spatial average    →  (3, n_frames, n_freqs_per_band)  [optional: fixed resize]
        → normalise [0, 1]   →  RGB image  (3, H, W)

Frequency bands (default, can be overridden):
    R  —  delta + theta :  0 –  8 Hz  (slow rhythms)
    G  —  alpha         :  8 – 13 Hz  (idle / relaxed)
    B  —  beta + gamma  : 13 – 40 Hz  (active motor imagery)

Usage
-----
    transformer = EEGToSpectrogramRGB(sfreq=160.0, img_size=64)
    X_imgs = transformer.transform(X)   # X: (n_trials, n_channels, n_times)
    # X_imgs: (n_trials, 3, 64, 64)  — float32 in [0, 1]

    # Or with channel selection (recommended for motor imagery):
    motor_channels = [6, 7, 8, 9, 10, 11, 12]   # C-row indices
    transformer = EEGToSpectrogramRGB(sfreq=160.0, img_size=64,
                                      channel_indices=motor_channels)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import stft
from scipy.ndimage import zoom


class EEGToSpectrogramRGB:
    """
    Transform raw EEG trials  →  RGB spectrogram images.

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz.
    img_size : int
        Output image will be (img_size × img_size) pixels. Default 64.
    nperseg : int
        STFT window length (samples). Default 64.
        Rule of thumb: sfreq // 4  gives ~4 Hz freq resolution at 160 Hz.
    noverlap : int | None
        STFT overlap (samples). None → nperseg // 2.
    bands : list of (float, float) | None
        Three frequency bands mapped to R, G, B respectively.
        None → [(0, 8), (8, 13), (13, 40)].
    channel_indices : list[int] | None
        Subset of channels to average spatially.
        None → all channels.
    log_power : bool
        Apply log1p to the power spectrum before band extraction.
        Usually improves contrast. Default True.
    """

    def __init__(
        self,
        sfreq: float,
        img_size: int = 64,
        nperseg: int = 64,
        noverlap: Optional[int] = None,
        bands: Optional[List[Tuple[float, float]]] = None,
        channel_indices: Optional[List[int]] = None,
        log_power: bool = True,
    ):
        self.sfreq           = sfreq
        self.img_size        = img_size
        self.nperseg         = nperseg
        self.noverlap        = noverlap if noverlap is not None else nperseg // 2
        self.bands           = bands or [(0.0, 8.0), (8.0, 13.0), (13.0, 40.0)]
        self.channel_indices = channel_indices
        self.log_power       = log_power

        assert len(self.bands) == 3, "Exactly 3 bands required (R, G, B)."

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
        """Alias so it can be used in sklearn-style pipelines."""
        return self.transform(X)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _trial_to_rgb(self, trial: np.ndarray) -> np.ndarray:
        if self.channel_indices is not None:
            trial = trial[self.channel_indices, :]

        freqs, _, Zxx = stft(
            trial,
            fs=self.sfreq,
            nperseg=self.nperseg,
            noverlap=self.noverlap,
            axis=-1,
        )
        power = np.abs(Zxx) ** 2   # (n_ch, n_freqs, n_frames)

        if self.log_power:
            power = np.log1p(power)

        # sum instead of mean - preserves relative magnitude between channels
        power_combined = power.sum(axis=0)   # (n_freqs, n_frames)

        channels = []
        for (f_low, f_high) in self.bands:
            band_mask = (freqs >= f_low) & (freqs < f_high)
            band_map  = power_combined[band_mask, :]
            if band_map.shape[0] == 0:
                band_map = np.zeros((1, power_combined.shape[1]), dtype=np.float32)
            band_img = self._resize(band_map, self.img_size, self.img_size)
            channels.append(band_img)

        rgb = np.stack(channels, axis=0).astype(np.float32)
        rgb = self._normalise(rgb)
        return rgb
    
    @staticmethod
    def _resize(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """Bilinear-like resize using scipy zoom."""
        h, w = arr.shape
        zoom_h = target_h / h
        zoom_w = target_w / w
        return zoom(arr, (zoom_h, zoom_w), order=1)         # order=1 → bilinear

    @staticmethod
    def _normalise(rgb: np.ndarray) -> np.ndarray:
        """Per-channel min-max normalisation to [0, 1]."""
        out = np.empty_like(rgb)
        for c in range(rgb.shape[0]):
            ch   = rgb[c]
            vmin = ch.min()
            vmax = ch.max()
            if vmax > vmin:
                out[c] = (ch - vmin) / (vmax - vmin)
            else:
                out[c] = np.zeros_like(ch)
        return out


# ---------------------------------------------------------------------------
# Quick sanity check (run directly: python -m src.preprocessing.transforms.spectrogram)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import time

    sfreq    = 160.0
    n_trials = 100
    n_ch     = 64
    n_times  = int(3.0 * sfreq)   # 3-second trials @ 160 Hz

    rng = np.random.default_rng(42)
    X   = rng.standard_normal((n_trials, n_ch, n_times)).astype('float32')

    transformer = EEGToSpectrogramRGB(sfreq=sfreq, img_size=64)

    t0     = time.perf_counter()
    images = transformer.transform(X)
    elapsed = time.perf_counter() - t0

    print(f'Input  shape : {X.shape}')
    print(f'Output shape : {images.shape}')
    print(f'dtype        : {images.dtype}')
    print(f'value range  : [{images.min():.3f}, {images.max():.3f}]')
    print(f'Time         : {elapsed:.2f}s  ({elapsed/n_trials*1000:.1f} ms/trial)')
    print('OK')