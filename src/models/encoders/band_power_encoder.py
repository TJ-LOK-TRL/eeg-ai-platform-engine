# src/models/encoders/band_power_encoder.py
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.preprocessing.transforms.filtering import FilterBankTransform


# Same default bands as PSDEncoder — same bands, different power estimate,
# so the two are directly comparable.
_DEFAULT_BANDS: List[Tuple[float, float]] = [
    (0.5,  4.0),   # delta
    (4.0,  8.0),   # theta
    (8.0,  13.0),  # alpha
    (13.0, 30.0),  # beta
    (30.0, 45.0),  # gamma
]


@dataclass
class BandPowerHParams(BaseHParams):
    bands: List[Tuple[float, float]] = field(default_factory=lambda: _DEFAULT_BANDS)


class BandPowerEncoder(BaseEncoder[BandPowerHParams]):
    """
    Band power feature extractor — the classic ERD/ERS-style band power:
    bandpass-filter each channel into `bands` (via FilterBankTransform,
    src/preprocessing/transforms/filtering.py) then take the variance of
    the filtered signal as the power in that band.

    Different from PSDEncoder: PSD estimates power via Welch's method
    (frequency-domain, windowed/averaged periodogram). This computes
    power directly in the time domain after bandpass filtering — same
    bands as PSDEncoder by default, different computation, so the two
    are directly comparable.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_bands)
    """

    def __init__(self, specs: DataSpecs, hparams: BandPowerHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.bands       = hparams.bands
        self.sfreq       = specs.sfreq
        self._filterbank = FilterBankTransform(bands=self.bands, sfreq=self.sfreq)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        X_fb  = self._filterbank.transform(X)          # (n_trials, n_bands, n_channels, n_times)
        power = X_fb.var(axis=3)                        # (n_trials, n_bands, n_channels)
        return (
            power.transpose(0, 2, 1)                    # (n_trials, n_channels, n_bands)
            .reshape(n_trials, n_channels * len(self.bands))
            .astype(np.float32)
        )
