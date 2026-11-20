# src/models/encoders/bispectrum_encoder.py
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple
from scipy.signal import stft

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class BispectrumHParams(BaseHParams):
    freq_pairs: List[Tuple[float, float]] = field(default_factory=lambda: [
        (2.0,   2.0),   # delta+delta -> 4.0 Hz
        (2.0,   6.0),   # delta+theta -> 8.0 Hz
        (2.0,  10.5),   # delta+alpha -> 12.5 Hz
        (2.0,  21.5),   # delta+beta  -> 23.5 Hz
        (6.0,   6.0),   # theta+theta -> 12.0 Hz
        (6.0,  10.5),   # theta+alpha -> 16.5 Hz
        (6.0,  21.5),   # theta+beta  -> 27.5 Hz
        (10.5, 10.5),   # alpha+alpha -> 21.0 Hz
        (10.5, 21.5),   # alpha+beta  -> 32.0 Hz
    ])
    nperseg: int = 128


class BispectrumEncoder(BaseEncoder[BispectrumHParams]):
    """
    Bicoherence (normalized bispectrum) feature extractor.

    Genuinely different mechanism from PAC (31): PAC measures phase (of a
    slow band) modulating amplitude (of a fast band), two DIFFERENT
    physical quantities. Bispectrum measures quadratic PHASE coupling
    among three frequencies f1, f2, f1+f2 WITHIN the same channel - do
    the phases of two oscillations combine coherently to produce energy
    at their sum frequency, more than chance. Also different from PLV
    (17) / Coherence (28): those measure coupling BETWEEN channels at the
    SAME frequency; bispectrum measures coupling WITHIN one channel
    across DIFFERENT frequencies, like PAC, but via a third-order
    (phase-phase-phase) statistic instead of phase-amplitude.

    All connectivity/coupling mechanisms tried so far in this study (PLV,
    Coherence, PAC, RQA, STE) landed near chance - this tests whether
    that pattern is about coupling BETWEEN channels/frequencies in
    general, or specifically about the mechanisms tried, since
    bicoherence is a genuinely different 3rd-order statistic none of the
    others computed.

    For each (f1, f2) pair, bins are picked from a single trial-wide STFT
    (scipy.signal.stft, `nperseg` samples/segment) - segments across time
    serve as the ensemble average required by the bicoherence estimator
    (same STFT-ensemble trick used by CoherenceEncoder):

        B(f1,f2)   = mean_segments( Z(f1) * Z(f2) * conj(Z(f1+f2)) )
        bic(f1,f2) = |B(f1,f2)| / sqrt(mean(|Z(f1)Z(f2)|^2) * mean(|Z(f1+f2)|^2) + eps)

    Cost scales O(n_channels), NOT O(n_channels^2) like PLV/Coherence
    (bispectrum here is intra-channel, not a channel pair) - cheap enough
    to run at the full 128 channels, unlike the other coupling encoders
    which needed 32.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * len(freq_pairs))
    """

    def __init__(self, specs: DataSpecs, hparams: BispectrumHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq      = specs.sfreq
        self.freq_pairs = hparams.freq_pairs
        self.nperseg    = hparams.nperseg

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        n_pairs = len(self.freq_pairs)
        features = np.empty((n_trials, n_channels, n_pairs), dtype=np.float32)

        for t in range(n_trials):
            freqs, _, Zxx = stft(
                X[t], fs=self.sfreq, nperseg=self.nperseg, axis=-1,
                detrend='constant', boundary=None, padded=False,
            )
            # Zxx: (n_channels, n_freqs, n_segments)
            for p, (f1, f2) in enumerate(self.freq_pairs):
                i1 = int(np.argmin(np.abs(freqs - f1)))
                i2 = int(np.argmin(np.abs(freqs - f2)))
                i3 = int(np.argmin(np.abs(freqs - (f1 + f2))))

                Z1, Z2, Z3 = Zxx[:, i1, :], Zxx[:, i2, :], Zxx[:, i3, :]  # (C, S)

                B    = np.mean(Z1 * Z2 * np.conj(Z3), axis=-1)  # (C,)
                norm = np.sqrt(
                    np.mean(np.abs(Z1 * Z2) ** 2, axis=-1)
                    * np.mean(np.abs(Z3) ** 2, axis=-1)
                    + 1e-12
                )
                features[t, :, p] = np.abs(B) / norm

        return features.reshape(n_trials, -1)
