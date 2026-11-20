# src/models/encoders/stfc_encoder.py
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.preprocessing.transforms.covariance import fast_oas_covariances


@dataclass
class STFCHParams(BaseHParams):
    n_lags:   int = 2   # number of time-delayed copies stacked as extra channels (includes lag 0)
    lag_step: int = 4   # spacing between consecutive lags, in samples


class STFCEncoder(BaseEncoder[STFCHParams]):
    """
    Space-Time-Frequency Covariance (STFC) via Hankel-augmented channels.

    Builds an augmented multichannel signal by stacking `n_lags` time-
    shifted copies of the original channels (lag 0, lag_step, 2*lag_step,
    ...) along the channel axis - a spatial Hankel embedding. A SINGLE
    Covariance + TangentSpace pair (pyriemann, same primitives as
    RiemannianEncoder) is then fit on this (n_channels*n_lags)-dimensional
    signal.

    Genuinely different from both RiemannianEncoder (09/10, spatial
    covariance only, one time snapshot) and SlidingRiemannianEncoder (41,
    several independent spatial-only covariances across time windows):
    here the temporal autocorrelation structure and the spatial covariance
    are captured jointly in ONE matrix - cross-terms between channel i at
    lag 0 and channel j at lag_step encode spatio-temporal coupling that
    neither prior Riemannian encoder can represent.

    Cost: TangentSpace feature count scales as
    O((n_channels*n_lags)^2), and the underlying covariance/log-map
    operations scale roughly as O((n_channels*n_lags)^3) per trial - the
    same channel-count sensitivity that made RiemannianEncoder at 128
    channels take 18.6h in 10. Keep n_lags small and pair with 32 (or
    fewer) channels.

    Measured empirically: n_lags=2 (64 augmented channels at 32ch input)
    fits in ~1s/subject. n_lags=3 (96 augmented channels) was tried first
    and never converged (killed after several minutes even with a larger
    lag_step) - the extra collinearity between near-duplicate lagged
    channel blocks appears to leave pyriemann's TangentSpace Frechet-mean
    solver in an ill-conditioned regime, not just a bigger-but-tractable
    matrix. n_lags=2 is the default for this reason, not just for speed.

    fit() required - TangentSpace must be fitted on training covariances.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, (n_channels*n_lags)*(n_channels*n_lags+1)/2)
    """

    def __init__(self, specs: DataSpecs, hparams: STFCHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.n_lags   = hparams.n_lags
        self.lag_step = hparams.lag_step
        self._ts: Optional[TangentSpace] = None

    def _augment(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, n_times = X.shape
        max_lag = (self.n_lags - 1) * self.lag_step
        n_valid = n_times - max_lag
        blocks: List[np.ndarray] = []
        for lag_idx in range(self.n_lags):
            start = lag_idx * self.lag_step
            blocks.append(X[:, :, start:start + n_valid])
        return np.concatenate(blocks, axis=1)  # (n_trials, n_channels*n_lags, n_valid)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Per-trial covariance of the Hankel-augmented signal - the
        split-independent part of fit()/extract_features() (see
        RiemannianEncoder for why OAS covariance is safe to cache per trial;
        _augment() is itself a pure per-trial function of X).
        """
        X_aug = self._augment(X).astype(np.float64)
        with threadpool_limits(limits=1):
            return fast_oas_covariances(X_aug)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        # threadpool_limits(1): see RiemannianEncoder.fit_from_trial_features -
        # TangentSpace's Frechet-mean solver is dominated by BLAS
        # thread-coordination overhead on many small matrices, not the
        # actual math, at this machine's core count.
        with threadpool_limits(limits=1):
            ts = TangentSpace()
            ts.fit(features_train)
            self._ts = ts

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1):
            return self._ts.transform(features)
