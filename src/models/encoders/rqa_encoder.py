# src/models/encoders/rqa_encoder.py
import numpy as np
from dataclasses import dataclass
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


def _coarse_grain(x: np.ndarray, max_len: int) -> np.ndarray:
    n = len(x)
    if n <= max_len:
        return x
    block = int(np.ceil(n / max_len))
    n_new = n // block
    return x[: n_new * block].reshape(n_new, block).mean(axis=1)


def _embed(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    n_vec = len(x) - (m - 1) * tau
    idx = np.arange(m) * tau
    return np.stack([x[i + idx] for i in range(n_vec)], axis=0)


def _line_lengths(mask_1d: np.ndarray) -> np.ndarray:
    """Run lengths of consecutive True values in a 1D boolean array."""
    if not mask_1d.any():
        return np.array([], dtype=np.int64)
    padded = np.concatenate(([False], mask_1d, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return ends - starts


def _rqa_channel(
    x: np.ndarray, m: int, tau: int, eps_frac: float, l_min: int, v_min: int, max_len: int
) -> np.ndarray:
    x = _coarse_grain(x, max_len)
    emb = _embed(x, m, tau)
    n = len(emb)
    if n < 2:
        return np.zeros(4, dtype=np.float32)

    eps = eps_frac * np.std(x)
    if eps <= 0:
        return np.zeros(4, dtype=np.float32)

    dist = cdist(emb, emb, metric='chebyshev')
    R = dist <= eps
    n_recurrent = int(R.sum()) - n  # exclude main diagonal (self-recurrence)
    if n_recurrent <= 0:
        return np.zeros(4, dtype=np.float32)

    rr = n_recurrent / (n * (n - 1))

    diag_lengths = []
    for offset in range(1, n):
        for diag in (np.diagonal(R, offset=offset), np.diagonal(R, offset=-offset)):
            diag_lengths.extend(_line_lengths(diag))
    diag_lengths = np.array(diag_lengths, dtype=np.int64)
    diag_det = diag_lengths[diag_lengths >= l_min]
    det = diag_det.sum() / n_recurrent if len(diag_det) else 0.0

    if len(diag_det):
        _, counts = np.unique(diag_det, return_counts=True)
        probs = counts / counts.sum()
        entr = float(-np.sum(probs * np.log(probs)))
    else:
        entr = 0.0

    vert_lengths = []
    for col in range(n):
        vert_lengths.extend(_line_lengths(R[:, col]))
    vert_lengths = np.array(vert_lengths, dtype=np.int64)
    vert_lam = vert_lengths[vert_lengths >= v_min]
    lam = vert_lam.sum() / n_recurrent if len(vert_lam) else 0.0

    return np.array([rr, det, lam, entr], dtype=np.float32)


def _extract_trial(
    trial: np.ndarray, m: int, tau: int, eps_frac: float, l_min: int, v_min: int, max_len: int
) -> np.ndarray:
    """Module-level (picklable) worker: RQA features for every channel of one trial."""
    channel_feats = [
        _rqa_channel(ch.astype(np.float64), m, tau, eps_frac, l_min, v_min, max_len) for ch in trial
    ]
    return np.concatenate(channel_feats)


@dataclass
class RQAHParams(BaseHParams):
    m:        int   = 3     # embedding dimension (delay embedding)
    tau:      int   = 2     # embedding delay
    eps_frac: float = 0.2   # recurrence threshold = eps_frac * std(signal)
    l_min:    int   = 2     # minimum diagonal line length for determinism
    v_min:    int   = 2     # minimum vertical line length for laminarity
    max_len:  int   = 250   # coarse-grain signal to at most this many samples before embedding


class RQAEncoder(BaseEncoder[RQAHParams]):
    """
    Recurrence Quantification Analysis (RQA) - Eckmann et al. (1987) /
    Marwan et al. (2007).

    Per channel, reconstructs the phase-space trajectory via delay
    embedding (x(t), x(t+tau), ..., x(t+(m-1)*tau)), builds the
    recurrence matrix R[i,j] = 1 if the Chebyshev distance between
    embedded vectors i and j is <= eps (eps proportional to the signal's
    std, same normalisation convention as MultiscaleEntropyEncoder's r),
    and extracts 4 features from its diagonal/vertical line structure:
      [0] RR   - Recurrence Rate: overall density of recurrence points.
      [1] DET  - Determinism: fraction of recurrence points that form
                  diagonal lines (length >= l_min), i.e. deterministic,
                  predictable trajectory segments vs. isolated points.
      [2] LAM  - Laminarity: fraction of recurrence points that form
                  vertical lines (length >= v_min), i.e. laminar/stalled
                  states where the trajectory barely moves.
      [3] ENTR - Shannon entropy of the diagonal line length
                  distribution: richness of the deterministic structure.

    Genuinely different from FractalDimensionEncoder (30, a single scalar
    from the 1D signal's length/roughness) and from AutoregressiveEncoder
    (15, a linear parametric model): RQA looks at the geometry and
    stability of reconstructed phase-space trajectories (attractor
    topology), not at amplitude statistics or a single-number complexity
    index.

    Cost: O(n^2) per channel (pairwise distance over embedded vectors,
    plus a Python loop over ~2n diagonals for line-length extraction),
    the most expensive per-channel encoder in this study; extraction is
    parallelised across trials via joblib, same approach as EMD/PAC/MSE.

    To keep this feasible, the signal is coarse-grained (block mean) down
    to at most `max_len` samples before embedding when longer than that -
    a factor-of-N^2 saving that trades fine temporal resolution for
    tractable runtime, same trade-off already used by the coarse-graining
    step in MultiscaleEntropyEncoder/MultiscalePermutationEntropyEncoder,
    just applied once here instead of per-scale.

    No split-dependent fit - trial_features() is the whole computation.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * 4)
    """

    def __init__(self, specs: DataSpecs, hparams: RQAHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.m        = hparams.m
        self.tau      = hparams.tau
        self.eps_frac = hparams.eps_frac
        self.l_min    = hparams.l_min
        self.v_min    = hparams.v_min
        self.max_len  = hparams.max_len

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(
            delayed(_extract_trial)(
                trial, self.m, self.tau, self.eps_frac, self.l_min, self.v_min, self.max_len
            )
            for trial in X
        )
        return np.array(results, dtype=np.float32)
