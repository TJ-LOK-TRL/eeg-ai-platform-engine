# src/models/encoders/permutation_entropy_encoder.py
import numpy as np
from dataclasses import dataclass
from math import factorial, log
from typing import List

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class MultiscalePermutationEntropyHParams(BaseHParams):
    order:     int  = 3      # ordinal pattern length (Bandt & Pompe)
    delay:     int  = 1      # tau, spacing between samples in the pattern
    n_scales:  int  = 6      # coarse-graining scales: 1..n_scales
    normalize: bool = True   # divide by log(order!) -> entropy in [0, 1]


class MultiscalePermutationEntropyEncoder(BaseEncoder[MultiscalePermutationEntropyHParams]):
    """
    Multiscale Permutation Entropy (MPE) - Bandt & Pompe (2002, ordinal
    patterns) + Costa et al. (2002, multi-scale coarse-graining), as
    combined in Aziz & Arif (2005).

    For each channel and each scale s in [1..n_scales]: coarse-grains the
    signal into non-overlapping windows of length s (mean), then computes
    the (optionally normalised) Shannon entropy of the distribution of
    ordinal patterns of order `order` with delay `delay` over the
    coarse-grained signal.

    Genuinely different from EntropyEncoder (05, Shannon/Sample/Approx
    over raw amplitude) and FractalDimensionEncoder (30, Higuchi/Katz/
    Petrosian over raw amplitude): permutation entropy is invariant to
    signal amplitude - it only looks at the relative order of
    neighbouring samples (ordinal patterns), not their value. The
    multi-scale coarse-graining exposes whether the complexity lives in
    fast or slow scales, something none of the single-scale encoders
    (Hjorth, AR, DWT, Entropy, FractalDim) capture.

    No split-dependent fit - trial_features() is the whole computation.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_scales)
    """

    def __init__(self, specs: DataSpecs, hparams: MultiscalePermutationEntropyHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.order      = hparams.order
        self.delay      = hparams.delay
        self.n_scales   = hparams.n_scales
        self.normalize  = hparams.normalize
        self._max_entropy: float = log(factorial(self.order))
        self._min_len: int = (self.order - 1) * self.delay + 1

    def _permutation_entropy(self, x: np.ndarray) -> float:
        m, tau = self.order, self.delay
        n = len(x)
        n_windows = n - (m - 1) * tau
        if n_windows < 1:
            return 0.0

        idx = np.arange(m) * tau
        # (n_windows, m): each row is one ordinal window
        windows = np.stack([x[i + idx] for i in range(n_windows)], axis=0)
        patterns = np.argsort(windows, axis=1)  # ordinal pattern per row

        # encode each pattern (m integers in [0, m-1]) as a single unique integer
        radix = (m ** np.arange(m)).astype(np.int64)
        codes = patterns.astype(np.int64) @ radix

        _, counts = np.unique(codes, return_counts=True)
        probs = counts / counts.sum()
        pe = float(-np.sum(probs * np.log(probs)))

        if self.normalize and self._max_entropy > 0:
            pe /= self._max_entropy
        return pe

    @staticmethod
    def _coarse_grain(x: np.ndarray, scale: int) -> np.ndarray:
        if scale == 1:
            return x
        n_new = len(x) // scale
        if n_new < 1:
            return x[:0]
        return x[: n_new * scale].reshape(n_new, scale).mean(axis=1)

    def _extract_channel(self, channel: np.ndarray) -> np.ndarray:
        channel64 = channel.astype(np.float64)
        features: List[float] = []
        for scale in range(1, self.n_scales + 1):
            coarse = self._coarse_grain(channel64, scale)
            if len(coarse) < self._min_len:
                features.append(0.0)
                continue
            features.append(self._permutation_entropy(coarse))
        return np.array(features, dtype=np.float32)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        all_features: List[np.ndarray] = []
        for trial in X:
            channel_features = [self._extract_channel(ch) for ch in trial]
            all_features.append(np.concatenate(channel_features))
        return np.array(all_features, dtype=np.float32)