# src/models/encoders/autoregressive_encoder.py
import numpy as np
from dataclasses import dataclass
from statsmodels.regression.linear_model import burg

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class AutoregressiveHParams(BaseHParams):
    order: int = 6  # typical for EEG/BCI AR features (Pfurtscheller-style)


class AutoregressiveEncoder(BaseEncoder[AutoregressiveHParams]):
    """
    Autoregressive (Burg's method) feature extractor.
    Fits an AR(order) model per channel per trial via Burg's algorithm
    (statsmodels.regression.linear_model.burg) and uses the AR
    coefficients + residual variance as features.

    Unlike Hjorth (time-domain statistics) or PSD/Entropy (non-parametric
    spectral estimates via Welch's periodogram), AR coefficients are a
    parametric model of each channel's linear-prediction structure —
    a different family of feature entirely.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * (order + 1))  — order AR coefficients
            + 1 residual variance, per channel.
    """

    def __init__(self, specs: DataSpecs, hparams: AutoregressiveHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.order = hparams.order

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        features = np.zeros((n_trials, n_channels * (self.order + 1)), dtype=np.float32)

        for i, trial in enumerate(X):
            for j, channel in enumerate(trial):
                # a constant channel has no linear-prediction structure (Burg's estimate is 0/0):
                # its coefficients and residual variance stay 0
                if np.ptp(channel) == 0:
                    continue
                rho, sigma2 = burg(channel.astype(np.float64), order=self.order, demean=True)
                start = j * (self.order + 1)
                features[i, start:start + self.order] = rho
                features[i, start + self.order] = sigma2

        return features
