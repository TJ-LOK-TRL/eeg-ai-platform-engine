# src/models/encoders/motif_synchronization_encoder.py
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import List, Literal, Tuple
from scipy.signal import butter, sosfilt
from joblib import Parallel, delayed

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder

_DEFAULT_BANDS: List[Tuple[float, float]] = [(lo, lo + 3.0) for lo in range(12, 45, 3)]  # 12-15, ..., 42-45 Hz

LagStrategy = Literal['lag0', 'lag1', 'lag2', 'lag3', 'max_0123', 'max_123']


@dataclass
class MotifSynchronizationHParams(BaseHParams):
    bands:        List[Tuple[float, float]] = field(default_factory=lambda: list(_DEFAULT_BANDS))
    lag_strategy: LagStrategy               = 'max_123'
    filter_order: int                       = 4
    damping:      float                     = 0.85


def _bandpass_sos(low: float, high: float, sfreq: float, order: int) -> np.ndarray:
    return butter(order, [low, high], btype='band', fs=sfreq, output='sos')


def _motif_labels(X_band: np.ndarray) -> np.ndarray:
    """(n_channels, n_times) -> (n_channels, n_times-2) motif labels in {0,1,2,3}
    (ascending, peak, valley, descending), from the sign of the two
    consecutive differences within each 3-point sliding window (step 1)."""
    diffs = np.diff(X_band, axis=1)
    d1, d2 = diffs[:, :-1], diffs[:, 1:]
    up1, up2 = d1 > 0, d2 > 0
    return np.select(
        [up1 & up2, up1 & ~up2, ~up1 & up2],
        [0, 1, 2],
        default=3,
    ).astype(np.int64)


def _shift_match_matrix(onehot: np.ndarray, shift: int) -> np.ndarray:
    """onehot: (n_channels, T, 4). Returns (n_channels, n_channels) directed
    match-count matrix for a given shift: mat[i, j] = matches between
    channel i's motif at t and channel j's motif at t+shift (i "leads" j).
    shift=0 gives a symmetric (undirected) matrix."""
    if shift == 0:
        A, B = onehot, onehot
    else:
        A, B = onehot[:, :-shift, :], onehot[:, shift:, :]
    return np.einsum('itk,jtk->ij', A, B)


def _connectivity_matrix(onehot: np.ndarray, lag_strategy: str) -> np.ndarray:
    if lag_strategy == 'lag0':
        mat = _shift_match_matrix(onehot, 0)
    elif lag_strategy in ('lag1', 'lag2', 'lag3'):
        mat = _shift_match_matrix(onehot, int(lag_strategy[-1]))
    elif lag_strategy == 'max_123':
        mat = np.maximum.reduce([_shift_match_matrix(onehot, s) for s in (1, 2, 3)])
    elif lag_strategy == 'max_0123':
        mat = np.maximum.reduce([_shift_match_matrix(onehot, s) for s in (0, 1, 2, 3)])
    else:
        raise ValueError(f'Unknown lag_strategy: {lag_strategy}')

    n = mat.shape[0]
    off_diag = ~np.eye(n, dtype=bool)
    mat = mat.astype(np.float32)
    mat[np.eye(n, dtype=bool)] = 0.0  # self-connectivity excluded (trivially maximal, not a real edge)

    lo, hi = mat[off_diag].min(), mat[off_diag].max()
    if hi > lo:
        mat[off_diag] = (mat[off_diag] - lo) / (hi - lo)
    return mat


def _graph_metrics(mat: np.ndarray, damping: float) -> np.ndarray:
    """mat: (n_channels, n_channels) normalized directed weighted adjacency.
    Returns (n_channels * 2,) = [out_strength..., pagerank*100...]."""
    n = mat.shape[0]
    out_strength = mat.sum(axis=1)

    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    rows, cols = np.nonzero(mat)
    G.add_weighted_edges_from(zip(rows.tolist(), cols.tolist(), mat[rows, cols].tolist()))
    try:
        pr = nx.pagerank(G, alpha=damping, weight='weight')
    except nx.PowerIterationFailedConvergence:
        pr = {i: 1.0 / n for i in range(n)}
    pagerank = np.array([pr.get(i, 0.0) for i in range(n)], dtype=np.float32) * 100.0

    return np.concatenate([out_strength.astype(np.float32), pagerank])


def _extract_trial(
    trial:        np.ndarray,
    sos_list:     List[np.ndarray],
    lag_strategy: str,
    damping:      float,
) -> np.ndarray:
    """Module-level (picklable) worker: MS connectivity + graph metrics for
    every frequency band of one trial. trial: (n_channels, n_times)."""
    band_feats = []
    for sos in sos_list:
        X_band = sosfilt(sos, trial, axis=1)
        motifs = _motif_labels(X_band)
        onehot = np.eye(4, dtype=np.float32)[motifs]
        mat = _connectivity_matrix(onehot, lag_strategy)
        band_feats.append(_graph_metrics(mat, damping))
    return np.concatenate(band_feats)


class MotifSynchronizationEncoder(BaseEncoder[MotifSynchronizationHParams]):
    """
    Motif Synchronization (MS) functional connectivity encoder.

    Rosário et al. (2015) method, applied here per Abreu, Vazquez &
    Castellano (2026, Biomed. Phys. Eng. Express 12 025019) — the first
    application of MS to Inner Speech BCI, reporting 43.7% (10-subject
    mean, 4-class) on this same dataset with the 'max_123' lag strategy.

    Per band, per trial: each channel's signal is converted into a motif
    sequence (3-point sliding window, step 1) — a qualitative label for
    the local shape (ascending / peak / valley / descending), based only
    on the sign of the two consecutive differences within the window, not
    their magnitude. Connectivity between two channels is the number of
    positions where their motif sequences agree, optionally after
    shifting one sequence relative to the other by `lag_strategy` samples
    (a "lagged" match). Shifting is directional: i "leads" j. All
    lag_strategy options except 'lag0' therefore yield a directed graph;
    'max_123' (the paper's best strategy) takes, per channel pair, the
    max agreement count over shifts 1-3 samples, deliberately excluding
    lag 0 to avoid the volume-conduction inflation the paper documents
    (Figure 5) at zero lag.

    Per band, the resulting directed weighted adjacency matrix is
    min-max normalized (self-connectivity excluded from both the min/max
    computation and the final matrix, since a channel trivially agrees
    with a shifted version of itself far more than with any other
    channel — not implemented in the paper's methods text explicitly,
    but standard practice to avoid this trivial self-loop dominating the
    normalization range). Two node-level graph metrics are then
    extracted via networkx: out-strength (row sum) and PageRank
    Centrality (damping=0.85, ×100 rescale to match strength's numeric
    range, per the paper).

    Output layout: for each of the 11 bands (12-15, 15-18, ..., 42-45 Hz,
    the paper's default), 128 out-strength values followed by 128
    PageRank values, concatenated band by band — matching the paper's
    2816 (=11×128×2) feature layout for the full 128-channel montage.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_bands * n_channels * 2)
    """

    def __init__(self, specs: DataSpecs, hparams: MotifSynchronizationHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq        = specs.sfreq
        self.lag_strategy = hparams.lag_strategy
        self.damping      = hparams.damping
        self._sos_list    = [
            _bandpass_sos(lo, hi, self.sfreq, hparams.filter_order)
            for lo, hi in hparams.bands
        ]

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(
            delayed(_extract_trial)(trial, self._sos_list, self.lag_strategy, self.damping)
            for trial in X
        )
        return np.array(results, dtype=np.float32)
