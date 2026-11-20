# src/models/encoders/spectral_encoder.py
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass, field

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class SpectralHParams(BaseHParams):
    nperseg:     int                        = 256
    rolloff_pct: float                      = 0.85
    bands:       List[Tuple[float, float]]  = field(default_factory=lambda: [
        (0.5,  4.0),   # delta
        (4.0,  8.0),   # theta
        (8.0,  13.0),  # alpha
        (13.0, 30.0),  # beta
        (30.0, 45.0),  # gamma
    ])


def _zero_if_undefined(value: float) -> float:
    """Skewness and kurtosis are 0/0 for constant values (a flat channel has an all-zero spectrum)."""
    return 0.0 if np.isnan(value) else float(value)


class SpectralEncoder(BaseEncoder[SpectralHParams]):
    """
    Spectral feature extractor.
    Extracts frequency-domain features per channel:
    dominant frequency, spectral centroid, bandwidth, rolloff,
    spectral skewness, spectral kurtosis, and band powers.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_features)
    """

    def __init__(self, specs: DataSpecs, hparams: SpectralHParams):
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq       = specs.sfreq        
        self.bands       = hparams.bands
        self.nperseg     = hparams.nperseg
        self.rolloff_pct = hparams.rolloff_pct

    def _extract_channel(self, channel: np.ndarray) -> np.ndarray:
        from scipy.signal import welch
        from scipy.stats import skew, kurtosis

        freqs: np.ndarray
        psd:   np.ndarray
        freqs, psd = welch(channel.astype(np.float64), fs=self.sfreq, nperseg=min(self.nperseg, len(channel)))

        total_power: float = float(np.sum(psd)) + 1e-8

        dominant_freq: float = float(freqs[np.argmax(psd)])
        centroid:      float = float(np.sum(freqs * psd) / total_power)
        bandwidth:     float = float(
            np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / total_power)
        )

        cumulative_power: np.ndarray = np.cumsum(psd)
        rolloff_idx:      int        = int(
            np.searchsorted(cumulative_power, self.rolloff_pct * total_power)
        )
        rolloff: float = float(freqs[min(rolloff_idx, len(freqs) - 1)])

        spec_skew:     float = _zero_if_undefined(skew(psd))
        spec_kurtosis: float = _zero_if_undefined(kurtosis(psd))

        band_powers: List[float] = []
        for fmin, fmax in self.bands:
            mask: np.ndarray = (freqs >= fmin) & (freqs < fmax)
            band_powers.append(float(psd[mask].mean()) if mask.any() else 0.0)

        return np.array([
            dominant_freq, centroid, bandwidth, rolloff,
            spec_skew, spec_kurtosis,
            *band_powers,
        ], dtype=np.float32)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        all_features: List[np.ndarray] = []
        for trial in X:
            channel_features: List[np.ndarray] = [
                self._extract_channel(ch) for ch in trial
            ]
            all_features.append(np.concatenate(channel_features))
        return np.array(all_features, dtype=np.float32)