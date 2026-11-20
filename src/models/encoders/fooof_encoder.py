# src/models/encoders/fooof_encoder.py
import warnings
import numpy as np
from dataclasses import dataclass
from scipy.signal import welch
from joblib import Parallel, delayed

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class FOOOFHParams(BaseHParams):
    freq_range:   tuple = (1.0, 45.0)
    max_n_peaks:  int   = 3
    nperseg:      int   = 256


def _extract_channel(ch: np.ndarray, sfreq: float, freq_range: tuple, max_n_peaks: int, nperseg: int) -> np.ndarray:
    """Module-level (picklable) worker, one channel's FOOOF fit."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=DeprecationWarning)
        from fooof import FOOOF

    freqs, psd = welch(ch.astype(np.float64), fs=sfreq, nperseg=min(nperseg, len(ch)))

    fm = FOOOF(max_n_peaks=max_n_peaks, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            fm.fit(freqs, psd, freq_range)
            offset, exponent = fm.aperiodic_params_
            peaks = fm.peak_params_  # (n_peaks_found, 3): [CF, PW, BW]
        except Exception:
            offset, exponent = 0.0, 0.0
            peaks = np.empty((0, 3))

    peak_feats = np.zeros((max_n_peaks, 3), dtype=np.float32)
    n = min(len(peaks), max_n_peaks)
    if n:
        peak_feats[:n] = peaks[:n]

    return np.concatenate([
        np.array([offset, exponent], dtype=np.float32),
        peak_feats.reshape(-1),
    ])


def _extract_trial(trial: np.ndarray, sfreq: float, freq_range: tuple, max_n_peaks: int, nperseg: int) -> np.ndarray:
    return np.concatenate([
        _extract_channel(ch, sfreq, freq_range, max_n_peaks, nperseg) for ch in trial
    ])


class FOOOFEncoder(BaseEncoder[FOOOFHParams]):
    """
    FOOOF / specparam (Fitting Oscillations & One-Over-F) feature
    extractor - parametrizes the power spectrum into an aperiodic
    component (1/f offset + exponent) and up to max_n_peaks periodic
    oscillatory peaks (center frequency, power, bandwidth).

    Genuinely different from PSD/Spectral/BandPower: those all just sum
    or describe raw power per band. FOOOF explicitly separates the
    broadband 1/f trend from the narrowband oscillatory peaks riding on
    top of it, testing whether that decomposition (rather than raw band
    power) is what carries the signal Spectral (25) found.

    Peaks are padded with zeros / truncated to a fixed max_n_peaks so
    the output size stays constant despite FOOOF finding a variable
    number of peaks per channel per trial.

    Features per channel (2 + max_n_peaks*3): aperiodic offset,
    aperiodic exponent, then [center_freq, power, bandwidth] per peak.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * (2 + max_n_peaks * 3))
    """

    def __init__(self, specs: DataSpecs, hparams: FOOOFHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq        = specs.sfreq
        self.freq_range   = hparams.freq_range
        self.max_n_peaks  = hparams.max_n_peaks
        self.nperseg      = hparams.nperseg

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        results = Parallel(n_jobs=-1)(
            delayed(_extract_trial)(trial, self.sfreq, self.freq_range, self.max_n_peaks, self.nperseg)
            for trial in X
        )
        return np.array(results, dtype=np.float32)
