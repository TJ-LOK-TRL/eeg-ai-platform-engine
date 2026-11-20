# src/models/encoders/psd_encoder.py
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple
from scipy.signal import welch

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


_DEFAULT_BANDS: List[Tuple[float, float]] = [
    (0.5,  4.0),   # delta
    (4.0,  8.0),   # theta
    (8.0,  13.0),  # alpha
    (13.0, 30.0),  # beta
    (30.0, 45.0),  # gamma
]


@dataclass
class PSDHParams(BaseHParams):
    bands:   List[Tuple[float, float]] = field(default_factory=lambda: _DEFAULT_BANDS)
    nperseg: int                       = 256


class PSDEncoder(BaseEncoder[PSDHParams]):
    """
    Power Spectral Density feature extractor.
    Extracts mean power per frequency band per channel.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_bands)

    Usage:
        encoder = PSDEncoder(specs, hparams)
        model = EncoderClassifierWrapper(encoder, XGBoostClassifier())
    """

    def __init__(self, specs: DataSpecs, hparams: PSDHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq   = specs.sfreq
        self.bands   = hparams.bands
        self.nperseg = hparams.nperseg

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Extract PSD features.
        Input:  (n_trials, n_channels, n_times)
        Output: (n_trials, n_channels * n_bands)
        """
        n_trials, n_channels, _ = X.shape
        n_bands  = len(self.bands)
        features = np.zeros((n_trials, n_channels * n_bands), dtype=np.float32)

        for i, trial in enumerate(X):
            for j, channel in enumerate(trial):
                freqs, psd = welch(channel, fs=self.sfreq, nperseg=self.nperseg)
                for k, (fmin, fmax) in enumerate(self.bands):
                    mask = (freqs >= fmin) & (freqs < fmax)
                    features[i, j * n_bands + k] = psd[mask].mean()

        return features