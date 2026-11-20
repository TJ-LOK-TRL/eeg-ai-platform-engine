# src/models/encoders/sliding_entropy_encoder.py
import numpy as np
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.models.encoders.entropy_encoder import EntropyEncoder, EntropyHParams
from src.models.wrappers.sliding_encoder import SlidingEncoder


@dataclass
class SlidingEntropyHParams(BaseHParams):
    n_windows: int   = 4     # number of overlapping temporal windows
    overlap:   float = 0.5   # overlap fraction between consecutive windows


class SlidingEntropyEncoder(BaseEncoder[SlidingEntropyHParams]):
    """
    Sliding / Windowed Entropy feature extractor.

    EntropyEncoder (05) computes ONE set of spectral/band entropy
    features per channel over the whole trial (~3.3s) - the same "erases
    temporal sequence" limitation that motivated SlidingRiemannianEncoder
    (41, +0.0526 confirmed), SlidingHjorthEncoder (78/84, +0.0223
    confirmed) and SlidingAutoregressiveEncoder (91/93, +0.0205
    confirmed). EntropyHParams has no hyperparameters of its own to tune
    (same situation as HjorthHParams - spectral/band entropy are
    parameter-free statistics, unlike AR's order or DWT's levels), so
    windowing is the only lever available to test whether "janelar ajuda"
    generalizes here too - same reasoning that motivated
    SlidingHjorthEncoder (78).

    Same window geometry as the other Sliding* encoders (n_windows
    overlapping windows, `overlap` fraction between consecutive
    windows); stateless per window (Welch-based entropy doesn't need
    fitting on training data) - `fit()` just precomputes the window
    slices from n_times.

    Per channel per window, same 7 features as EntropyEncoder:
    spectral_entropy, approx_entropy (std of first differences), and
    5 band entropies (delta/theta/alpha/beta/gamma).

    Thin wrapper around the generic SlidingEncoder
    (src/models/wrappers/sliding_encoder.py), windowing EntropyEncoder -
    kept as its own class (rather than callers using SlidingEncoder
    directly) for backward-compat with existing quick_tests scripts that
    import SlidingEntropyEncoder/SlidingEntropyHParams by name.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_windows * n_channels * 7)
    """

    def __init__(self, specs: DataSpecs, hparams: SlidingEntropyHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq     = specs.sfreq
        self.n_windows = hparams.n_windows
        self.overlap   = hparams.overlap
        self._sliding = SlidingEncoder(
            encoder_factory=lambda: EntropyEncoder(specs, EntropyHParams()),
            n_windows=hparams.n_windows,
            overlap=hparams.overlap,
        )

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return self._sliding.trial_features(X)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        self._sliding.fit_from_trial_features(features_train, y_train)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return self._sliding.transform_from_trial_features(features)
