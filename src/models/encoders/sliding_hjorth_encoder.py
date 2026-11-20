# src/models/encoders/sliding_hjorth_encoder.py
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class SlidingHjorthHParams(BaseHParams):
    n_windows: int   = 4     # number of overlapping temporal windows
    overlap:   float = 0.5   # overlap fraction between consecutive windows


class SlidingHjorthEncoder(BaseEncoder[SlidingHjorthHParams]):
    """
    Sliding / Windowed Hjorth parameters.

    HjorthEncoder (03) computes Activity/Mobility/Complexity ONCE per
    trial, over the whole ~3.3s window - the same "erases temporal
    sequence" limitation that motivated SlidingRiemannianEncoder (41)
    and MultiscaleSlidingRiemannianEncoder (49), both of which improved
    substantially over their static counterparts by windowing instead
    (+0.0526 and +0.0908 over the static Riemannian, respectively).
    HjorthHParams has no hyperparameters of its own to tune (Activity/
    Mobility/Complexity are parameter-free time-domain statistics), so
    windowing is the only lever available to test whether the "temporal
    segmentation helps" pattern generalizes beyond the Riemannian/
    covariance family to simple per-channel statistics.

    Same window geometry as SlidingRiemannianEncoder (n_windows
    overlapping windows, `overlap` fraction between consecutive
    windows) - stateless per window (Activity/Mobility/Complexity don't
    need fitting on training data, unlike Riemannian's per-window
    Covariance/TangentSpace), so `fit()` just precomputes the window
    slices from n_times.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_windows * n_channels * 3)
    """

    def __init__(self, specs: DataSpecs, hparams: SlidingHjorthHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.n_windows = hparams.n_windows
        self.overlap   = hparams.overlap

    def _compute_window_slices(self, n_times: int) -> List[Tuple[int, int]]:
        n_w = self.n_windows
        if n_w <= 1:
            return [(0, n_times)]

        window_len = n_times / (1 + (n_w - 1) * (1 - self.overlap))
        step = window_len * (1 - self.overlap)

        slices: List[Tuple[int, int]] = []
        for i in range(n_w):
            start = int(round(i * step))
            end = min(int(round(start + window_len)), n_times)
            start = min(start, end - 1)
            slices.append((start, end))
        return slices

    @staticmethod
    def _hjorth_block(X_win: np.ndarray) -> np.ndarray:
        """Activity/Mobility/Complexity per channel, vectorized over trials+channels."""
        dx  = np.diff(X_win, axis=-1)
        ddx = np.diff(dx, axis=-1)

        var_x   = X_win.var(axis=-1)
        var_dx  = dx.var(axis=-1)
        var_ddx = ddx.var(axis=-1)

        activity    = var_x
        mobility    = np.sqrt(var_dx / (var_x + 1e-8))
        mobility_dx = np.sqrt(var_ddx / (var_dx + 1e-8))
        complexity  = mobility_dx / (mobility + 1e-8)

        n_trials, n_channels = X_win.shape[0], X_win.shape[1]
        block = np.stack([activity, mobility, complexity], axis=-1)
        return block.reshape(n_trials, n_channels * 3).astype(np.float32)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        window_slices = self._compute_window_slices(X.shape[2])
        features = []
        for start, end in window_slices:
            features.append(self._hjorth_block(X[:, :, start:end]))
        return np.concatenate(features, axis=1)
