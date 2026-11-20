# src/models/encoders/coherence_encoder.py
import numpy as np
from dataclasses import dataclass
from itertools import combinations
from scipy.signal import stft

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class CoherenceHParams(BaseHParams):
    fmin:    float = 8.0
    fmax:    float = 30.0  # mu+beta, same band as ConnectivityEncoder (PLV) for a fair comparison
    nperseg: int   = 128


class CoherenceEncoder(BaseEncoder[CoherenceHParams]):
    """
    Magnitude-squared coherence functional-connectivity feature extractor.

    Different mechanism from ConnectivityEncoder (PLV): PLV measures pure
    phase synchronization, blind to amplitude. Coherence = |Sxy|^2 /
    (Sxx * Syy), a cross-spectral estimate that combines both amplitude
    and phase covariation between channels, per frequency, averaged over
    [fmin, fmax]. PLV already tested near chance for this task (17) ,
    coherence tests whether the missing amplitude component matters.

    Vectorized via a single STFT per channel (not per pair) , computing
    each channel's windowed spectrum once and combining via broadcasting
    is the same math as scipy.signal.coherence() called on every pair,
    but avoids recomputing each channel's spectrum n_channels-1 times.

    Feature count scales as n_channels*(n_channels-1)/2, same as
    ConnectivityEncoder , intended for a reduced channel set (e.g. 32
    channels), not the full 128.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * (n_channels - 1) / 2)
    """

    def __init__(self, specs: DataSpecs, hparams: CoherenceHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq   = specs.sfreq
        self.fmin    = hparams.fmin
        self.fmax    = hparams.fmax
        self.nperseg = hparams.nperseg

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        pairs = list(combinations(range(n_channels), 2))
        idx_i = np.array([i for i, _ in pairs])
        idx_j = np.array([j for _, j in pairs])

        features = np.empty((n_trials, len(pairs)), dtype=np.float32)

        for t in range(n_trials):
            freqs, _, Zxx = stft(
                X[t], fs=self.sfreq, nperseg=self.nperseg, axis=-1,
                detrend='constant', boundary=None, padded=False,
            )
            # Zxx: (n_channels, n_freqs, n_segments)
            mask = (freqs >= self.fmin) & (freqs <= self.fmax)
            Z    = Zxx[:, mask, :]                                    # (C, F, S)

            Sxx  = np.mean(np.abs(Z) ** 2, axis=-1)                   # (C, F)
            Sxy  = np.mean(Z[idx_i] * np.conj(Z[idx_j]), axis=-1)     # (n_pairs, F)

            denom = Sxx[idx_i] * Sxx[idx_j] + 1e-12                   # (n_pairs, F)
            coh   = (np.abs(Sxy) ** 2) / denom                        # (n_pairs, F)

            features[t] = coh.mean(axis=-1)

        return features
