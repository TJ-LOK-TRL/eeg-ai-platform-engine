# src/models/encoders/ste_encoder.py
import numpy as np
from dataclasses import dataclass
from joblib import Parallel, delayed
from typing import List, Sequence

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


def _ordinal_symbols(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    """Bandt & Pompe ordinal-pattern code per sliding window, same scheme as
    MultiscalePermutationEntropyEncoder. codes are bounded in [0, m**m)."""
    n = len(x)
    n_windows = n - (m - 1) * tau
    if n_windows < 1:
        return np.array([], dtype=np.int64)
    idx = np.arange(m) * tau
    windows = np.stack([x[i + idx] for i in range(n_windows)], axis=0)
    patterns = np.argsort(windows, axis=1)
    radix = (m ** np.arange(m)).astype(np.int64)
    return patterns.astype(np.int64) @ radix


def _joint_entropy(arrays: Sequence[np.ndarray], base: int) -> float:
    combined = arrays[0].astype(np.int64)
    for a in arrays[1:]:
        combined = combined * base + a.astype(np.int64)
    _, counts = np.unique(combined, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log(probs)))


def _extract_trial(trial: np.ndarray, m: int, tau: int) -> np.ndarray:
    """Module-level (picklable) worker: directed symbolic transfer entropy
    STE(j -> i) for every ordered pair of channels of one trial."""
    n_channels = trial.shape[0]
    symbols = [_ordinal_symbols(ch.astype(np.float64), m, tau) for ch in trial]
    base = m ** m

    features: List[float] = []
    for i in range(n_channels):
        x_t1 = symbols[i][1:]
        x_t  = symbols[i][:-1]
        if len(x_t) < 2:
            features.extend([0.0] * (n_channels - 1))
            continue
        h_xt     = _joint_entropy([x_t], base)
        h_xt1_xt = _joint_entropy([x_t1, x_t], base)
        for j in range(n_channels):
            if i == j:
                continue
            y_t = symbols[j][:-1]
            h_xt_yt     = _joint_entropy([x_t, y_t], base)
            h_xt1_xt_yt = _joint_entropy([x_t1, x_t, y_t], base)
            ste = h_xt1_xt + h_xt_yt - h_xt - h_xt1_xt_yt
            features.append(ste)
    return np.array(features, dtype=np.float32)


@dataclass
class STEHParams(BaseHParams):
    order: int = 3   # ordinal pattern length (Bandt & Pompe), same role as MPE's `order`
    delay: int = 1   # tau, spacing between samples in the pattern


class STEEncoder(BaseEncoder[STEHParams]):
    """
    Symbolic Transfer Entropy (STE) - Staniek & Lehnertz (2008).

    Directed, non-linear information flow between every ordered pair of
    channels: signals are first symbolised into ordinal patterns (Bandt &
    Pompe 2002, same scheme as MultiscalePermutationEntropyEncoder), then
    Transfer Entropy is estimated on the resulting symbol sequences via
    the standard conditional-mutual-information decomposition:
        STE(Y->X) = H(X_t+1, X_t) + H(X_t, Y_t) - H(X_t) - H(X_t+1, X_t, Y_t)
    (all entropies estimated by plug-in counting over symbol tuples).

    A last attempt at spatial connectivity in this study: PLV (17,
    0.2734), Coherence (28, 0.2933) and PAC (31, 0.2828) all failed at
    chance level - each measures either pure phase synchrony, phase+
    amplitude coupling within the same frequency, or cross-frequency
    coupling within a channel. STE measures something structurally
    different: directed, non-linear information flow between channels,
    immune to the linear phase artefacts (volume conduction, common
    reference) that are the classic confound for PLV/Coherence, since it
    only depends on the relative ORDER of samples (like MPE), not on
    phase estimated via Hilbert/STFT.

    Cost: n_channels*(n_channels-1) directed pairs (992 at 32 channels,
    twice PLV/Coherence's undirected 496), each needing 4 entropy
    estimates over the trial's ordinal-symbol sequences - extraction is
    parallelised across trials via joblib, same approach as RQA/MSE.

    No split-dependent fit - trial_features() is the whole computation.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * (n_channels - 1))
    """

    def __init__(self, specs: DataSpecs, hparams: STEHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.order = hparams.order
        self.delay = hparams.delay

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(
            delayed(_extract_trial)(trial, self.order, self.delay) for trial in X
        )
        return np.array(results, dtype=np.float32)
