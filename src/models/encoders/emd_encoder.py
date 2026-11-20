# src/models/encoders/emd_encoder.py
import numpy as np
from dataclasses import dataclass
from scipy.signal import hilbert
from PyEMD import EMD
from joblib import Parallel, delayed

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class EMDHParams(BaseHParams):
    n_imfs: int = 5  # fixed output size: pad with zeros / truncate extra IMFs


def _imf_features(imf: np.ndarray, sfreq: float) -> np.ndarray:
    energy = float(np.sum(imf ** 2))

    analytic  = hilbert(imf)
    amplitude = np.abs(analytic)
    phase     = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(phase) * sfreq / (2 * np.pi)

    return np.array([
        energy,
        float(amplitude.mean()), float(amplitude.std()),
        float(inst_freq.mean()) if len(inst_freq) else 0.0,
        float(inst_freq.std())  if len(inst_freq) else 0.0,
    ], dtype=np.float32)


def _extract_trial(trial: np.ndarray, sfreq: float, n_imfs: int) -> np.ndarray:
    """Module-level (picklable) worker: EMD + Hilbert features for every
    channel of one trial. A fresh EMD() is created per call , cheap, and
    avoids sharing sifting state across joblib worker processes."""
    emd = EMD()
    channel_feats = []
    for ch in trial:
        imfs  = emd(ch.astype(np.float64), max_imf=n_imfs)
        feats = np.zeros((n_imfs, 5), dtype=np.float32)
        n     = min(len(imfs), n_imfs)
        for i in range(n):
            feats[i] = _imf_features(imfs[i], sfreq)
        channel_feats.append(feats.reshape(-1))
    return np.concatenate(channel_feats)


class EMDEncoder(BaseEncoder[EMDHParams]):
    """
    Empirical Mode Decomposition (Hilbert-Huang) feature extractor.

    Genuinely different decomposition mechanism from DWT/Scattering: EMD
    is fully data-driven (no fixed basis functions like Fourier/wavelets)
    , each signal is sifted into a small number of Intrinsic Mode
    Functions (IMFs), each roughly a narrowband oscillation, ordered from
    highest to lowest frequency. Per IMF, extracts Hilbert-transform
    based features (energy + instantaneous amplitude/frequency stats),
    the "Hilbert" half of Hilbert-Huang.

    n_imfs is fixed for a stable output size: EMD produces a
    signal-dependent number of IMFs, so extras are dropped and missing
    ones are zero-padded.

    Features per IMF (5): energy, mean/std of the Hilbert envelope
    (instantaneous amplitude), mean/std of the instantaneous frequency.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_imfs * 5)
    """

    def __init__(self, specs: DataSpecs, hparams: EMDHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq  = specs.sfreq
        self.n_imfs = hparams.n_imfs

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(
            delayed(_extract_trial)(trial, self.sfreq, self.n_imfs) for trial in X
        )
        return np.array(results, dtype=np.float32)
