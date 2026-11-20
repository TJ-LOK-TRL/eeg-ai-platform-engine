# src/models/encoders/augmented_covariance_encoder.py
"""
Filter-bank augmented covariance encoder: FB-ACM and its period-lag variant FB-PACM.

Per frequency band (zero-phase FIR band-pass, Hamming window):
  1. delay embedding of the band signal, [x(t); x(t + l_1); ...; x(t + l_k)];
  2. OAS covariance of the embedded signal, per trial;
  3. tangent space at the Riemannian mean of the training covariances (one reference per block).
The tangent vectors of every block are concatenated.

Two lag rules (hparams.lag_mode):
  'fixed'   one lag of lag_sec seconds in every band (order 2): FB-ACM.
  'period'  lags (q, lag_ratio * q) with q = period_fraction / band centre frequency (order 3):
            each band is embedded on its own time scale, a quarter of its period by default.
With half_windows=True the blocks are computed on the whole trial and on each half of it
(3 blocks per band), so the features also follow how the band covariance changes during the trial.
FB-PACM = lag_mode='period', half_windows=True (the defaults).

In a half window the lags are scaled down, if needed, so the longest lag is at most half the
window; this only binds on very short trials.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits

from src.data.data_specs import DataSpecs
from src.models.core.base_encoder import BaseEncoder
from src.models.core.base_hparams import BaseHParams
from src.preprocessing.transforms.covariance import fast_oas_covariances


@dataclass
class AugmentedCovarianceHParams(BaseHParams):
    bands:           Tuple[Tuple[float, float], ...] = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
    lag_mode:        str   = 'period'   # 'period' (FB-PACM) or 'fixed' (FB-ACM)
    lag_sec:         float = 0.032      # 'fixed' only: the single lag, in seconds
    period_fraction: float = 0.25       # 'period' only: q as a fraction of the band-centre period
    lag_ratio:       int   = 4          # 'period' only: second lag = lag_ratio * q
    half_windows:    bool  = True       # also compute every block on each half of the trial


class AugmentedCovarianceEncoder(BaseEncoder[AugmentedCovarianceHParams]):
    """
    trial_features() returns the per-trial covariances of every block, shape
    (n_trials, n_blocks, d, d) with d = n_channels * (number of lags + 1); blocks are ordered
    window-major (whole trial, first half, second half), band-minor.
    fit_from_trial_features() fits one TangentSpace per block on the training trials.
    """

    def __init__(self, specs: DataSpecs, hparams: AugmentedCovarianceHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        if hparams.lag_mode not in ('period', 'fixed'):
            raise ValueError(f"lag_mode must be 'period' or 'fixed', got {hparams.lag_mode!r}")
        self._ts: List[TangentSpace] = []

    def band_lags(self) -> List[Tuple[int, ...]]:
        """Lags in samples for every band."""
        hp, fs = self.hparams, float(self.specs.sfreq)
        if hp.lag_mode == 'fixed':
            return [(max(1, int(round(hp.lag_sec * fs))),) for _ in hp.bands]
        lags = []
        for lo, hi in hp.bands:
            q = max(1, int(round(hp.period_fraction * fs / ((lo + hi) / 2))))
            lags.append((q, hp.lag_ratio * q))
        return lags

    def windows(self, n_times: int) -> List[Tuple[int, int]]:
        if not self.hparams.half_windows:
            return [(0, n_times)]
        return [(0, n_times), (0, n_times // 2), (n_times // 2, n_times)]

    @staticmethod
    def embed(xb: np.ndarray, lags: Tuple[int, ...]) -> np.ndarray:
        """(n, c, t) -> (n, c * (len(lags) + 1), t - max(lags)): the signal and its lagged copies."""
        t, longest = xb.shape[-1], max(lags)
        return np.concatenate([xb[..., :t - longest]] + [xb[..., l:t - longest + l] for l in lags], axis=1)

    @staticmethod
    def capped(lags: Tuple[int, ...], n_times: int) -> Tuple[int, ...]:
        """The lags scaled down so the longest is at most half of n_times."""
        k = min(1.0, (n_times / 2) / max(lags))
        return tuple(max(1, int(round(l * k))) for l in lags)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        from mne.filter import filter_data
        X = X.astype(np.float64)
        fs = float(self.specs.sfreq)
        n_times = X.shape[-1]
        band_signals = [filter_data(X, fs, lo, hi, method='fir', fir_window='hamming', verbose=False)
                        for lo, hi in self.hparams.bands]
        blocks = []
        with threadpool_limits(limits=1):
            for a, b in self.windows(n_times):
                for xb, lags in zip(band_signals, self.band_lags()):
                    if (a, b) != (0, n_times):
                        lags = self.capped(lags, b - a)
                    blocks.append(fast_oas_covariances(self.embed(xb[..., a:b], lags)))
        return np.stack(blocks, axis=1)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        with threadpool_limits(limits=1):
            self._ts = [TangentSpace(metric='riemann').fit(features_train[:, i]) for i in range(features_train.shape[1])]

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1):
            return np.concatenate([ts.transform(features[:, i]) for i, ts in enumerate(self._ts)], axis=1)
