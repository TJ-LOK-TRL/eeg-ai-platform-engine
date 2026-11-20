# src/models/encoders/sliding_spectral_encoder.py
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.models.encoders.spectral_encoder import SpectralEncoder, SpectralHParams
from src.models.wrappers.sliding_encoder import SlidingEncoder

_DEFAULT_BANDS: List[Tuple[float, float]] = [
    (0.5,  4.0),   # delta
    (4.0,  8.0),   # theta
    (8.0,  13.0),  # alpha
    (13.0, 30.0),  # beta
    (30.0, 45.0),  # gamma
]


@dataclass
class SlidingSpectralHParams(BaseHParams):
    n_windows:   int                        = 4     # number of overlapping temporal windows
    overlap:     float                      = 0.5   # overlap fraction between consecutive windows
    nperseg:     int                        = 256
    rolloff_pct: float                      = 0.85
    bands:       List[Tuple[float, float]]  = field(default_factory=lambda: _DEFAULT_BANDS)


class SlidingSpectralEncoder(BaseEncoder[SlidingSpectralHParams]):
    """
    Sliding / Windowed Spectral feature extractor.

    SpectralEncoder (25, 0.4995 with LDA - one of the strongest individual
    encoders of this study, and a member of the winning fusion) computes
    ONE set of spectral-shape features per channel over the whole trial
    (~3.3s) - the same "erases temporal sequence" limitation that
    motivated SlidingRiemannianEncoder (41, +0.0526 confirmed),
    SlidingHjorthEncoder (78/84, +0.0223 confirmed) and
    SlidingAutoregressiveEncoder (91/93, +0.0205 confirmed). Spectral is
    the strongest static encoder in this study that has never been
    windowed - this tests if the same "windowing helps" pattern
    generalizes to it too.

    Same window geometry as the other Sliding* encoders (n_windows
    overlapping windows, `overlap` fraction between consecutive
    windows); stateless per window (Welch-based spectral shape doesn't
    need fitting on training data) - `fit()` just precomputes the window
    slices from n_times. `nperseg` is automatically capped at the window
    length (via `min(nperseg, len(channel))`, same guard used by
    EntropyEncoder) since windows are shorter than the full trial.

    Per channel per window, same 6+n_bands features as SpectralEncoder:
    dominant frequency, spectral centroid, bandwidth, rolloff, spectral
    skewness, spectral kurtosis, and band powers (5 bands by default).

    Thin wrapper around the generic SlidingEncoder
    (src/models/wrappers/sliding_encoder.py), windowing SpectralEncoder -
    kept as its own class (rather than callers using SlidingEncoder
    directly) for backward-compat with existing quick_tests scripts that
    import SlidingSpectralEncoder/SlidingSpectralHParams by name.
    SpectralEncoder itself caps nperseg at the window length internally
    (min(nperseg, len(channel))), so no extra guard is needed here.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_windows * n_channels * (6 + n_bands))
    """

    def __init__(self, specs: DataSpecs, hparams: SlidingSpectralHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq       = specs.sfreq
        self.n_windows   = hparams.n_windows
        self.overlap     = hparams.overlap
        self.nperseg     = hparams.nperseg
        self.rolloff_pct = hparams.rolloff_pct
        self.bands       = hparams.bands
        self._sliding = SlidingEncoder(
            encoder_factory=lambda: SpectralEncoder(specs, SpectralHParams(
                nperseg=hparams.nperseg, rolloff_pct=hparams.rolloff_pct, bands=hparams.bands,
            )),
            n_windows=hparams.n_windows,
            overlap=hparams.overlap,
        )

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return self._sliding.trial_features(X)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        self._sliding.fit_from_trial_features(features_train, y_train)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return self._sliding.transform_from_trial_features(features)
