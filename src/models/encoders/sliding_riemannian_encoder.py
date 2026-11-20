# src/models/encoders/sliding_riemannian_encoder.py
import numpy as np
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.models.encoders.riemannian_encoder import RiemannianEncoder, RiemannianHParams
from src.models.wrappers.sliding_encoder import SlidingEncoder


@dataclass
class SlidingRiemannianHParams(BaseHParams):
    n_windows: int   = 4     # number of overlapping temporal windows
    overlap:   float = 0.5   # overlap fraction between consecutive windows


class SlidingRiemannianEncoder(BaseEncoder[SlidingRiemannianHParams]):
    """
    Sliding / Windowed Riemannian Tangent Space.

    RiemannianEncoder (09/10) computes ONE covariance per trial over the
    whole window (~3.3s) - it erases any temporal sequence within the
    trial. Here the trial is split into `n_windows` overlapping temporal
    windows (`overlap` fraction between consecutive windows), Covariance
    + TangentSpace is fit independently per window (fit only on
    X_train), and the resulting features are concatenated.

    Motivation (Inner Speech is a sequential process: motor preparation
    -> inner articulation -> monitoring): a single trial-wide covariance
    may be blending distinct phases of that process into one matrix;
    shorter windows may capture the temporal evolution of that
    covariance instead.

    Cost: roughly n_windows x the cost of the static RiemannianEncoder
    (each window fits its own Covariances/TangentSpace pair) - at 32
    channels the static RiemannianEncoder (09) took 60.6s total, so
    n_windows=4 should land in the order of a few minutes.

    Thin wrapper around the generic SlidingEncoder
    (src/models/wrappers/sliding_encoder.py), windowing RiemannianEncoder
    - kept as its own class (rather than callers using SlidingEncoder
    directly) for backward-compat with existing quick_tests scripts that
    import SlidingRiemannianEncoder/SlidingRiemannianHParams by name.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_windows * n_channels*(n_channels+1)/2)
    """

    def __init__(self, specs: DataSpecs, hparams: SlidingRiemannianHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.n_windows = hparams.n_windows
        self.overlap   = hparams.overlap
        self._sliding = SlidingEncoder(
            encoder_factory=lambda: RiemannianEncoder(specs, RiemannianHParams()),
            n_windows=hparams.n_windows,
            overlap=hparams.overlap,
        )

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return self._sliding.trial_features(X)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        self._sliding.fit_from_trial_features(features_train, y_train)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return self._sliding.transform_from_trial_features(features)
