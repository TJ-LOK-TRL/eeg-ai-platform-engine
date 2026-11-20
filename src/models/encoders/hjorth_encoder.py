# src/models/encoders/hjorth_encoder.py
from dataclasses import dataclass

import numpy as np

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class HjorthHParams(BaseHParams):
    pass  # no hyperparameters


class HjorthEncoder(BaseEncoder[HjorthHParams]):
    """
    Hjorth parameters feature extractor (Hjorth 1970).
    Computes Activity, Mobility and Complexity per channel.

    Activity   — variance of the signal
    Mobility   — sqrt(var(dx) / var(x))
    Complexity — mobility(dx) / mobility(x)

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * 3)
    """

    def __init__(self, specs: DataSpecs, hparams: HjorthHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        features: np.ndarray    = np.zeros((n_trials, n_channels * 3), dtype=np.float32)

        for i, trial in enumerate(X):
            for j, channel in enumerate(trial):
                dx:  np.ndarray = np.diff(channel)
                ddx: np.ndarray = np.diff(dx)

                var_x:   float = float(np.var(channel))
                var_dx:  float = float(np.var(dx))
                var_ddx: float = float(np.var(ddx))

                activity:    float = var_x
                mobility:    float = float(np.sqrt(var_dx / (var_x + 1e-8)))
                mobility_dx: float = float(np.sqrt(var_ddx / (var_dx + 1e-8)))
                complexity:  float = mobility_dx / (mobility + 1e-8)

                features[i, j * 3]     = activity
                features[i, j * 3 + 1] = mobility
                features[i, j * 3 + 2] = complexity

        return features