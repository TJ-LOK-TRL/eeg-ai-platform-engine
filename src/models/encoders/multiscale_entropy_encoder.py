# src/models/encoders/multiscale_entropy_encoder.py
import numpy as np
from dataclasses import dataclass
from scipy.spatial import cKDTree
from joblib import Parallel, delayed

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


def _coarse_grain(x: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return x
    n_new = len(x) // scale
    if n_new < 1:
        return x[:0]
    return x[: n_new * scale].reshape(n_new, scale).mean(axis=1)


def _sample_entropy(x: np.ndarray, m: int, r_frac: float) -> float:
    n = len(x)
    n_vec = n - m
    if n_vec < 2:
        return 0.0

    r = r_frac * np.std(x)
    if r <= 0:
        return 0.0

    emb_m  = np.stack([x[i:i + m] for i in range(n_vec)], axis=0)
    emb_m1 = np.stack([x[i:i + m + 1] for i in range(n_vec)], axis=0)

    tree_m  = cKDTree(emb_m)
    tree_m1 = cKDTree(emb_m1)
    # count_neighbors sums matches (incl. self-match); subtract the diagonal
    b = tree_m.count_neighbors(tree_m, r, p=np.inf) - n_vec
    a = tree_m1.count_neighbors(tree_m1, r, p=np.inf) - n_vec

    if a <= 0 or b <= 0:
        return 0.0
    return float(-np.log(a / b))


def _extract_trial(trial: np.ndarray, m: int, r_frac: float, n_scales: int) -> np.ndarray:
    """Module-level (picklable) worker: MSE features for every channel of one trial."""
    channel_feats = []
    for ch in trial:
        ch64 = ch.astype(np.float64)
        feats = [
            _sample_entropy(_coarse_grain(ch64, scale), m, r_frac)
            for scale in range(1, n_scales + 1)
        ]
        channel_feats.append(np.array(feats, dtype=np.float32))
    return np.concatenate(channel_feats)


@dataclass
class MultiscaleEntropyHParams(BaseHParams):
    m:         int   = 2      # pattern length (embedding dimension)
    r_frac:    float = 0.2    # tolerance = r_frac * std(signal), Costa et al. (2002)
    n_scales:  int   = 6      # coarse-graining scales: 1..n_scales


class MultiscaleEntropyEncoder(BaseEncoder[MultiscaleEntropyHParams]):
    """
    Multiscale Entropy (MSE) - Costa, Goldberger & Peng (2002).

    For each channel and each scale s in [1..n_scales]: coarse-grains the
    signal into non-overlapping windows of length s (mean), then computes
    the Sample Entropy (Richman & Moorman, 2000) of the coarse-grained
    signal - the negative log ratio of how often length-m patterns that
    match (Chebyshev distance <= r) keep matching when extended to m+1.

    Genuinely different from MultiscalePermutationEntropyEncoder (39):
    SampEn compares real amplitudes between patterns (sensitive to signal
    magnitude, only invariant to global scale via the r normalisation),
    while permutation entropy only looks at relative order (invariant to
    any monotonic transform of amplitude). Also differs from
    EntropyEncoder (05, approx_entropy is just the std of first
    differences, a coarse proxy, no coarse-graining) - here Sample
    Entropy is computed properly (match counting via KD-tree, Chebyshev
    distance), across multiple temporal scales.

    SampEn via KD-tree (scipy.spatial.cKDTree, p=inf == Chebyshev) instead
    of the classic O(n^2) pairwise loop - O(n log n) per scale. Even so,
    SampEn is markedly more expensive than MultiscalePermutationEntropy's
    O(n) argsort (~0.45s/trial at 32 channels vs. MPE's sub-second for
    128), so extraction is parallelised across trials via joblib - same
    approach as EMDEncoder/PACEncoder.

    No split-dependent fit - trial_features() is the whole computation.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_scales)
    """

    def __init__(self, specs: DataSpecs, hparams: MultiscaleEntropyHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.m        = hparams.m
        self.r_frac   = hparams.r_frac
        self.n_scales = hparams.n_scales

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(
            delayed(_extract_trial)(trial, self.m, self.r_frac, self.n_scales) for trial in X
        )
        return np.array(results, dtype=np.float32)
