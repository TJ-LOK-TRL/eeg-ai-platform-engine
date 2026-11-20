# src/models/encoders/dwt_encoder.py
import numpy as np
from typing import List
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class DWTHParams(BaseHParams):
    wavelet: str = 'db4'
    levels:  int = 5


class DWTEncoder(BaseEncoder[DWTHParams]):
    """
    Discrete Wavelet Transform feature extractor.
    Extracts statistical features from DWT coefficients per channel per level.
    Features per level: band_power, mean_abs, waveform_length, rms, std, fractal_length.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_levels * 6)
    """

    def __init__(self, specs: DataSpecs, hparams: DWTHParams):
        super().__init__(specs=specs, hparams=hparams)
        self.wavelet = hparams.wavelet
        self.levels  = hparams.levels

    def _extract_trial(self, trial: np.ndarray) -> np.ndarray:
        """
        Extract DWT features for one trial.
        trial: (n_channels, n_times)
        returns: (n_channels * n_levels * 6,)
        """
        import pywt
        channel_features: List[np.ndarray] = []

        for channel in trial:
            coeffs: List[np.ndarray] = pywt.wavedec(
                channel.astype(np.float64), self.wavelet, level=self.levels
            )
            level_features: List[float] = []
            for coef in coeffs:
                band_power:      float = float(np.sum(coef ** 2))
                mean_abs:        float = float(np.mean(np.abs(coef)))
                waveform_length: float = float(np.sum(np.abs(np.diff(coef))))
                rms:             float = float(np.sqrt(np.mean(coef ** 2)))
                std:             float = float(np.std(coef))
                # fractal length — Higuchi-inspired normalised waveform length
                fractal_length:  float = waveform_length / (len(coef) + 1e-8)
                level_features.extend([
                    band_power, mean_abs, waveform_length, rms, std, fractal_length
                ])
            channel_features.append(np.array(level_features))

        return np.concatenate(channel_features)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        features: np.ndarray = np.array([
            self._extract_trial(trial) for trial in X
        ], dtype=np.float32)
        return features