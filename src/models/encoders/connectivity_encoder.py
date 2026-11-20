# src/models/encoders/connectivity_encoder.py
import numpy as np
from dataclasses import dataclass
from itertools import combinations
from scipy.signal import hilbert

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.preprocessing.transforms.filtering import BandpassFilter


@dataclass
class ConnectivityHParams(BaseHParams):
    fmin: float = 8.0
    fmax: float = 30.0  # mu+beta, common choice for oscillatory-connectivity BCI features


class ConnectivityEncoder(BaseEncoder[ConnectivityHParams]):
    """
    Phase Locking Value (PLV) functional-connectivity feature extractor.

    Unlike every per-channel encoder in this framework (Hjorth, PSD,
    Entropy, Autoregressive, BandPower — all blind to cross-channel
    relationships) or the amplitude/power-covariance encoders (CSP,
    Riemannian), PLV measures phase synchronization between EACH PAIR of
    channels, independent of signal amplitude — a genuinely different
    signal property (phase relationships, not power/amplitude).

    Computes: bandpass filter to [fmin, fmax] -> Hilbert transform ->
    instantaneous phase per channel -> PLV = |mean(exp(i*(phase_i-phase_j)))|
    over time, for every channel pair.

    Feature count scales as n_channels*(n_channels-1)/2 — quadratic in
    channels, so this is intended for a reduced channel set (e.g. 32
    channels -> 496 features), not the full 128 (8128 features would
    repeat the high-dimension/few-trials overfitting already seen with
    128-channel Riemannian and the order-3 triplet encoder).

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * (n_channels - 1) / 2)
    """

    def __init__(self, specs: DataSpecs, hparams: ConnectivityHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.fmin = hparams.fmin
        self.fmax = hparams.fmax
        self._bandpass = BandpassFilter(sfreq=specs.sfreq, l_freq=hparams.fmin, h_freq=hparams.fmax)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        X_filt = self._bandpass.transform(X)               # (n_trials, n_channels, n_times)
        phase  = np.angle(hilbert(X_filt, axis=2))          # (n_trials, n_channels, n_times)

        pairs    = list(combinations(range(n_channels), 2))
        features = np.empty((n_trials, len(pairs)), dtype=np.float32)
        for idx, (i, j) in enumerate(pairs):
            phase_diff       = phase[:, i, :] - phase[:, j, :]
            features[:, idx] = np.abs(np.mean(np.exp(1j * phase_diff), axis=1))
        return features
