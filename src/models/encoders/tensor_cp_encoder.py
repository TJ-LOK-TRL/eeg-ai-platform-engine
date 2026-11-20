# src/models/encoders/tensor_cp_encoder.py
import numpy as np
from dataclasses import dataclass
from scipy.signal import stft
from typing import Optional, Tuple
import tensorly as tl
from tensorly.decomposition import parafac
from tensorly.tenalg import khatri_rao

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class TensorCPHParams(BaseHParams):
    rank:        int = 5    # number of trilinear (CP) components
    nperseg:     int = 64   # STFT window length, in samples
    noverlap:    int = 32   # STFT overlap, in samples
    n_iter_max:  int = 100  # max ALS iterations for the CP fit


class TensorCPEncoder(BaseEncoder[TensorCPHParams]):
    """
    Space-Frequency-Time Canonical Polyadic (CP/PARAFAC) decomposition.

    Every other encoder in this study that touches time-frequency
    structure (DWT, WaveletScattering, Spectral, FilterBank...) flattens
    the (channels, frequencies, time) representation into a feature
    vector before it reaches the classifier, discarding the trilinear
    interaction between the three modes. TensorCPEncoder instead treats
    ALL trials jointly as a single 4-way tensor
    (channels, frequencies, stft_time, trials) and fits ONE CP
    decomposition (ALS, via tensorly) across the whole training set,
    yielding four factor matrices A (channels x rank), B (frequencies x
    rank), C (stft_time x rank), D (trials x rank). D is used directly as
    the per-trial feature vector (rank features/trial, not per-channel -
    the most compact encoder in this study by a wide margin).

    Crucially this is NOT independent per-trial CP decomposition: fitting
    CP separately per trial would leave the components permuted/sign-
    flipped arbitrarily across trials (a well-known CP identifiability
    caveat), making the resulting features incomparable and useless for
    a classifier. Fitting jointly on X_train with the trial axis as a
    mode keeps A/B/C fixed and shared across all trials, and test trials
    are projected onto those same fixed factors via least squares
    (mode-3 unfolding: X_(3) = D @ khatri_rao([A,B,C]).T, solved for D
    given a new X_(3) and the frozen A,B,C) - the tensor equivalent of
    TangentSpace.transform() in RiemannianEncoder.

    fit() required - the CP factors A/B/C must be learned on training
    data only, then reused (never refit) to project val/test trials.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, rank)
    """

    def __init__(self, specs: DataSpecs, hparams: TensorCPHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.rank       = hparams.rank
        self.nperseg    = hparams.nperseg
        self.noverlap   = hparams.noverlap
        self.n_iter_max = hparams.n_iter_max
        self.sfreq      = specs.sfreq
        self._factors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None  # A, B, C

    def _build_tensor(self, X: np.ndarray) -> np.ndarray:
        """X: (n_trials, n_channels, n_times) -> (n_channels, n_freqs, n_stft_times, n_trials)."""
        trial_specs = []
        for trial in X:
            channel_specs = [
                np.abs(stft(ch.astype(np.float64), fs=self.sfreq,
                             nperseg=self.nperseg, noverlap=self.noverlap)[2])
                for ch in trial
            ]
            trial_specs.append(np.stack(channel_specs, axis=0))  # (n_channels, n_freqs, n_stft_times)
        return np.stack(trial_specs, axis=-1)  # (n_channels, n_freqs, n_stft_times, n_trials)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Per-trial STFT tensor - the split-independent part of fit()/
        extract_features() (each trial's spectrogram is computed
        independently of every other trial; only the joint CP
        decomposition below needs the training trials together).
        Returns (n_trials, n_channels, n_freqs, n_stft_times) - trial axis
        first, for consistency with every other encoder's trial_features();
        _build_tensor() puts it last, which is what tensorly's CP math below
        expects, so it's moved back with np.moveaxis.
        """
        return np.moveaxis(self._build_tensor(X), -1, 0)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: Optional[np.ndarray] = None) -> None:
        tensor = tl.tensor(np.moveaxis(features_train, 0, -1))
        weights, factors = parafac(tensor, rank=self.rank, n_iter_max=self.n_iter_max, init='svd')
        a, b, c = factors[0], factors[1], factors[2]
        a = a * weights[np.newaxis, :]  # fold the CP weights into the channel factor
        self._factors = (a, b, c)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        a, b, c = self._factors
        tensor = tl.tensor(np.moveaxis(features, 0, -1))
        x_unfold = tl.unfold(tensor, mode=3)          # (n_trials, n_channels*n_freqs*n_stft_times)
        k = khatri_rao([a, b, c])                      # (n_channels*n_freqs*n_stft_times, rank)
        d, *_ = np.linalg.lstsq(k, x_unfold.T, rcond=None)  # (rank, n_trials)
        return d.T.astype(np.float32)
