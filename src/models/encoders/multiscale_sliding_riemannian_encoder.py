# src/models/encoders/multiscale_sliding_riemannian_encoder.py
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.preprocessing.transforms.covariance import fast_oas_covariances


@dataclass
class MultiscaleSlidingRiemannianHParams(BaseHParams):
    window_secs: Tuple[float, ...] = (0.5, 1.5)  # window duration per scale, in seconds
    overlap:     float             = 0.5          # overlap fraction, shared across scales


class MultiscaleSlidingRiemannianEncoder(BaseEncoder[MultiscaleSlidingRiemannianHParams]):
    """
    Multiscale Sliding Riemannian Tangent Space.

    SlidingRiemannianEncoder (41) splits the trial into `n_windows`
    windows of a SINGLE, uniform duration. Here the trial is instead
    covered at SEVERAL window durations at once (`window_secs`, e.g. 0.5s
    short windows + 1.5s long windows) - each scale contributes its own
    set of overlapping windows spanning the whole trial, and every
    window (across every scale) gets its own independent Covariance +
    TangentSpace pair (fit only on X_train), concatenated at the end.

    Motivation: short windows can resolve fast articulatory/motor
    micro-events, long windows are needed to characterise sustained
    preparatory states - a single window duration forces a trade-off
    between the two; stacking scales avoids picking one resolution over
    the other, at the cost of more features (more windows) than either
    scale alone.

    Cost: total window count is the sum of window counts per scale (not
    a product) - each window is still only a 32x32-ish covariance
    matrix (cost close to the static RiemannianEncoder), so total cost
    is roughly (sum of windows across scales) x RiemannianEncoder's cost,
    same linear-in-window-count scaling already seen in
    SlidingRiemannianEncoder (41).

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_total_windows * n_channels*(n_channels+1)/2)
    """

    def __init__(self, specs: DataSpecs, hparams: MultiscaleSlidingRiemannianHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.window_secs = hparams.window_secs
        self.overlap     = hparams.overlap
        self.sfreq        = specs.sfreq
        self._ts_list: Optional[List[TangentSpace]] = None

    def _compute_window_slices(self, n_times: int) -> List[Tuple[int, int]]:
        slices: List[Tuple[int, int]] = []
        for win_sec in self.window_secs:
            window_len = max(int(round(win_sec * self.sfreq)), 2)
            window_len = min(window_len, n_times)
            step = max(int(round(window_len * (1 - self.overlap))), 1)
            n_w = max((n_times - window_len) // step + 1, 1)
            for i in range(n_w):
                start = i * step
                end = min(start + window_len, n_times)
                start = min(start, end - 1)
                slices.append((start, end))
        return slices

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Per-window, per-trial covariance - the split-independent part of
        fit()/extract_features() (see RiemannianEncoder for why OAS
        covariance is safe to cache per trial).
        Returns (n_trials, n_total_windows, n_channels, n_channels).
        """
        window_slices = self._compute_window_slices(X.shape[2])
        with threadpool_limits(limits=1):
            covs = [
                fast_oas_covariances(X[:, :, start:end].astype(np.float64))
                for start, end in window_slices
            ]
        return np.stack(covs, axis=1)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit one tangent-space reference per window from already-computed covariances.
        features_train: (n_trials, n_total_windows, n_channels, n_channels).

        threadpool_limits(1): see RiemannianEncoder.fit_from_trial_features -
        matters even more here, one TangentSpace Frechet-mean solve per
        window, each paying the same per-call BLAS thread-coordination
        overhead.
        """
        with threadpool_limits(limits=1):
            ts_list = []
            for i in range(features_train.shape[1]):
                ts = TangentSpace()
                ts.fit(features_train[:, i])
                ts_list.append(ts)
        self._ts_list = ts_list

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1):
            parts = [ts.transform(features[:, i]) for i, ts in enumerate(self._ts_list)]
        return np.concatenate(parts, axis=1)
