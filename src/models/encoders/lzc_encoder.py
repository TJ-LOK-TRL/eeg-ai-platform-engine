# src/models/encoders/lzc_encoder.py
import numpy as np
from dataclasses import dataclass
from joblib import Parallel, delayed

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


def _lz76_complexity(binary: str) -> int:
    """Kaspar & Schuster (1987) incremental parsing - counts the number
    of distinct subsequences encountered while scanning left to right."""
    n = len(binary)
    i, k, l = 0, 1, 1
    c, k_max = 1, 1
    while True:
        if binary[i + k - 1] != binary[l + k - 1]:
            k_max = max(k, k_max)
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    return c
                i, k, k_max = 0, 1, 1
            else:
                k = 1
        else:
            k += 1
            if l + k > n:
                c += 1
                return c


def _lzc_channel(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    threshold = np.median(x)
    binary = ''.join('1' if v > threshold else '0' for v in x)
    c = _lz76_complexity(binary)
    # Lempel-Ziv (1976) normalisation - removes the length dependence of c
    b = n / np.log2(n)
    return float(c / b)


def _extract_trial(trial: np.ndarray) -> np.ndarray:
    """Module-level (picklable) worker: LZC features for every channel of one trial."""
    return np.array([_lzc_channel(ch.astype(np.float64)) for ch in trial], dtype=np.float32)


@dataclass
class LZCHParams(BaseHParams):
    pass  # no hyperparameters - median-split binarisation is fixed


class LZCEncoder(BaseEncoder[LZCHParams]):
    """
    Lempel-Ziv Complexity (LZC) - Lempel & Ziv (1976), Kaspar & Schuster
    (1987) incremental parsing algorithm.

    Per channel: binarises the signal by a median split (1 if above the
    channel's median, 0 otherwise), then counts the number of distinct
    subsequences encountered while scanning the binary string left to
    right (each time the current substring hasn't been seen before as a
    substring of the sequence-so-far, a new "word" starts). Normalised by
    n / log2(n) to remove the trivial length dependence of the raw count.

    Genuinely different measure of complexity from anything else in this
    study: it is compressibility, not amplitude statistics (Hjorth/PSD),
    ordinal patterns (MultiscalePermutationEntropy), amplitude-matching
    entropy (MultiscaleEntropy/RQA) or a parametric model (Autoregressive)
    - a highly compressible (repetitive) signal gets a low LZC, a signal
    close to random gets a high one. No O(n^2) step (unlike RQA/MSE's
    pairwise distances), but the pure-Python Kaspar & Schuster parsing
    loop is still slower in practice than its "linear" complexity budget
    suggests (~4ms/channel measured on this dataset) - extraction is
    parallelised across trials via joblib, same approach as EMD/PAC/RQA.

    No split-dependent fit - trial_features() is the whole computation.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels)
    """

    def __init__(self, specs: DataSpecs, hparams: LZCHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(delayed(_extract_trial)(trial) for trial in X)
        return np.array(results, dtype=np.float32)
