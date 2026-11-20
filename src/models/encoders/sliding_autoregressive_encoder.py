# src/models/encoders/sliding_autoregressive_encoder.py
import numpy as np
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.models.encoders.autoregressive_encoder import AutoregressiveEncoder, AutoregressiveHParams
from src.models.wrappers.sliding_encoder import SlidingEncoder


@dataclass
class SlidingAutoregressiveHParams(BaseHParams):
    order:     int   = 2     # AR order per window (79/80: order=2 confirmed best over the whole trial)
    n_windows: int   = 4      # number of overlapping temporal windows
    overlap:   float = 0.5    # overlap fraction between consecutive windows


class SlidingAutoregressiveEncoder(BaseEncoder[SlidingAutoregressiveHParams]):
    """
    Sliding / Windowed Autoregressive (Burg's method) feature extractor.

    AutoregressiveEncoder (15) fits ONE AR(order) model per channel over
    the whole trial (~3.3s) - the same "erases temporal sequence"
    limitation that motivated SlidingRiemannianEncoder (41) and
    SlidingHjorthEncoder (78), both of which improved over their static
    counterparts by windowing instead (+0.0526 and +0.0223 confirmed,
    respectively). AR is the only strong block of the current best fusion
    (Top5_AR_Ridge, 86/89) that still fits a single model over the whole
    trial - this tests if the same "windowing helps" pattern generalizes
    here too.

    Same window geometry as SlidingRiemannianEncoder/SlidingHjorthEncoder
    (n_windows overlapping windows, `overlap` fraction between
    consecutive windows); stateless per window like SlidingHjorth (Burg
    fitting doesn't need training data beyond the trial itself, unlike
    Riemannian's Covariance/TangentSpace) - `fit()` just precomputes the
    window slices from n_times. `order` defaults to 2, not the original
    AutoregressiveEncoder default of 6, since 79/80 confirmed order=2 as
    the real upgrade (+0.0777) over order=6 for the whole-trial case.

    Thin wrapper around the generic SlidingEncoder
    (src/models/wrappers/sliding_encoder.py), windowing
    AutoregressiveEncoder - kept as its own class (rather than callers
    using SlidingEncoder directly) for backward-compat with existing
    quick_tests scripts that import SlidingAutoregressiveEncoder/
    SlidingAutoregressiveHParams by name.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_windows * n_channels * (order + 1))
    """

    def __init__(self, specs: DataSpecs, hparams: SlidingAutoregressiveHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.order     = hparams.order
        self.n_windows = hparams.n_windows
        self.overlap   = hparams.overlap
        self._sliding = SlidingEncoder(
            encoder_factory=lambda: AutoregressiveEncoder(specs, AutoregressiveHParams(order=hparams.order)),
            n_windows=hparams.n_windows,
            overlap=hparams.overlap,
        )

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return self._sliding.trial_features(X)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        self._sliding.fit_from_trial_features(features_train, y_train)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return self._sliding.transform_from_trial_features(features)
