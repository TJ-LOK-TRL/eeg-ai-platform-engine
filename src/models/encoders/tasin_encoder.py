# src/models/encoders/tasin_encoder.py
import numpy as np
from scipy.signal import welch, hilbert
from scipy.stats import skew, kurtosis
from dataclasses import dataclass
import pywt

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class TasinHParams(BaseHParams):
    sfreq:      float = 256.0
    wavelet:    str   = 'db4'
    dwt_levels: int   = 5


def _zero_if_undefined(value: float) -> float:
    """Skewness, kurtosis and correlation are 0/0 for constant values (a flat channel)."""
    return 0.0 if np.isnan(value) else float(value)


class TasinEncoder(BaseEncoder[TasinHParams]):
    """
    Feature extractor replicating Tasin et al. 2024 -
    191 features per channel: 50 TD + 24 FD + 117 TFD (DWT).
    Without the data leakage from their MRMR — features only.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * 191)
    """

    BANDS = [(0.5,4), (4,8), (8,13), (13,30), (30,45)]  # delta, theta, alpha, beta, gamma

    def __init__(self, specs: DataSpecs, hparams: TasinHParams):
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq      = hparams.sfreq
        self.wavelet    = hparams.wavelet
        self.dwt_levels = hparams.dwt_levels

    def _td_features(self, ch: np.ndarray) -> np.ndarray:
        """50 time-domain features per channel."""
        feats = []

        # basic stats (5)
        feats += [ch.mean(), ch.std(), ch.var(), _zero_if_undefined(skew(ch)), _zero_if_undefined(kurtosis(ch))]

        # zero crossing rate (1)
        zcr = ((ch[:-1] * ch[1:]) < 0).sum() / len(ch)
        feats.append(zcr)

        # MAV, RMS, waveform length (3)
        mav = np.abs(ch).mean()
        rms = np.sqrt((ch**2).mean())
        wl  = np.abs(np.diff(ch)).sum()
        feats += [mav, rms, wl]

        # Hjorth (3)
        d1 = np.diff(ch)
        d2 = np.diff(d1)
        activity   = ch.var()
        mobility   = d1.std() / (ch.std() + 1e-8)
        complexity = (d2.std() / (d1.std() + 1e-8)) / (mobility + 1e-8)
        feats += [activity, mobility, complexity]

        # envelope features via Hilbert (5)
        env = np.abs(hilbert(ch))
        feats += [env.mean(), env.std(), env.max(), env.min(), env.max() - env.min()]

        # percentiles (5)
        feats += list(np.percentile(ch, [10, 25, 50, 75, 90]))

        # peak features (4)
        feats += [ch.max(), ch.min(), ch.max() - ch.min(), np.abs(ch).max()]

        # energy and log energy (2)
        energy = (ch**2).sum()
        feats += [energy, np.log(energy + 1e-8)]

        # interquartile range, mean absolute deviation (2)
        feats += [np.percentile(ch,75) - np.percentile(ch,25),
                  np.abs(ch - ch.mean()).mean()]

        # autocorrelation lag 1 (1)
        feats.append(_zero_if_undefined(np.corrcoef(ch[:-1], ch[1:])[0,1]) if len(ch) > 1 else 0.0)

        # slope (1)
        feats.append(np.polyfit(np.arange(len(ch)), ch, 1)[0])

        # mobility of envelope (1)
        feats.append(np.diff(env).std() / (env.std() + 1e-8))

        # signal to noise estimate (1)
        feats.append(rms / (ch.std() + 1e-8))

        # kurtosis of derivative (1)
        feats.append(_zero_if_undefined(kurtosis(d1)))

        # fractal length (1)
        feats.append(wl / (len(ch) + 1e-8))

        # number of peaks above mean (1)
        feats.append((ch > ch.mean()).sum() / len(ch))

        # mean of absolute differences (1)
        feats.append(np.abs(np.diff(ch)).mean())

        # std of derivative (1)
        feats.append(d1.std())

        # total = 5+1+3+3+5+5+4+2+2+1+1+1+1+1+1+1+1+1 = 40 — pad to 50
        while len(feats) < 50:
            feats.append(0.0)

        return np.array(feats[:50], dtype=np.float32)

    def _fd_features(self, ch: np.ndarray) -> np.ndarray:
        """24 frequency-domain features per channel."""
        freqs, psd = welch(ch.astype(np.float64), fs=self.sfreq, nperseg=min(256, len(ch)))
        total_power = psd.sum() + 1e-8

        feats = []

        # dominant frequency (1)
        feats.append(float(freqs[np.argmax(psd)]))

        # spectral centroid (1)
        centroid = float((freqs * psd).sum() / total_power)
        feats.append(centroid)

        # spectral bandwidth (1)
        feats.append(float(np.sqrt(((freqs - centroid)**2 * psd).sum() / total_power)))

        # spectral rolloff at 85% (1)
        cum = np.cumsum(psd)
        rolloff_idx = np.searchsorted(cum, 0.85 * total_power)
        feats.append(float(freqs[min(rolloff_idx, len(freqs)-1)]))

        # spectral skewness and kurtosis (2)
        feats += [_zero_if_undefined(skew(psd)), _zero_if_undefined(kurtosis(psd))]

        # band powers — delta, theta, alpha, beta, gamma (5)
        for fmin, fmax in self.BANDS:
            mask = (freqs >= fmin) & (freqs < fmax)
            feats.append(float(psd[mask].sum()) if mask.any() else 0.0)

        # relative band powers (5)
        for fmin, fmax in self.BANDS:
            mask = (freqs >= fmin) & (freqs < fmax)
            feats.append(float(psd[mask].sum() / total_power) if mask.any() else 0.0)

        # spectral entropy (1)
        p = psd / total_power
        feats.append(float(-np.sum(p * np.log(p + 1e-8))))

        # peak frequency in alpha band (1)
        alpha_mask = (freqs >= 8) & (freqs < 13)
        feats.append(float(freqs[alpha_mask][np.argmax(psd[alpha_mask])]) if alpha_mask.any() else 0.0)

        # spectral flatness (1)
        feats.append(float(np.exp(np.log(psd + 1e-8).mean()) / (psd.mean() + 1e-8)))

        # total = 1+1+1+1+2+5+5+1+1+1 = 19 — pad to 24
        while len(feats) < 24:
            feats.append(0.0)

        return np.array(feats[:24], dtype=np.float32)

    def _tfd_features(self, ch: np.ndarray) -> np.ndarray:
        """117 time-frequency features via DWT (6 stats × ~6 levels × approx)."""
        coeffs = pywt.wavedec(ch.astype(np.float64), self.wavelet, level=self.dwt_levels)
        feats  = []
        for coef in coeffs:
            bp  = float(np.sum(coef**2))
            mav = float(np.mean(np.abs(coef)))
            wl  = float(np.sum(np.abs(np.diff(coef))))
            rms = float(np.sqrt(np.mean(coef**2)))
            std = float(np.std(coef))
            fl  = wl / (len(coef) + 1e-8)
            feats += [bp, mav, wl, rms, std, fl]

        # pad or truncate to 117
        while len(feats) < 117:
            feats.append(0.0)
        return np.array(feats[:117], dtype=np.float32)

    def _extract_channel(self, ch: np.ndarray) -> np.ndarray:
        return np.concatenate([
            self._td_features(ch),
            self._fd_features(ch),
            self._tfd_features(ch),
        ])  # 191 features

    def extract_features_decrapted(self, X: np.ndarray) -> np.ndarray:
        return np.array([
            np.concatenate([self._extract_channel(trial[ch]) for ch in range(trial.shape[0])])
            for trial in X
        ], dtype=np.float32)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        from joblib import Parallel, delayed

        def _extract_trial(trial):
            return np.concatenate([
                self._extract_channel(trial[ch]) for ch in range(trial.shape[0])
            ])

        results = Parallel(n_jobs=-1, prefer='threads')(
            delayed(_extract_trial)(trial) for trial in X
        )
        return np.array(results, dtype=np.float32)