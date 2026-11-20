# src/models/encoders/pac_encoder.py
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder
from src.preprocessing.transforms.filtering import BandpassFilter


@dataclass
class PACHParams(BaseHParams):
    phase_bands: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.5, 4.0),   # delta
        (4.0, 8.0),   # theta
        (8.0, 13.0),  # alpha
    ])
    amplitude_bands: List[Tuple[float, float]] = field(default_factory=lambda: [
        (13.0, 30.0),  # beta
        (30.0, 45.0),  # gamma
    ])


class PACEncoder(BaseEncoder[PACHParams]):
    """
    Phase-Amplitude Coupling (cross-frequency coupling) feature extractor,
    Mean Vector Length method (Canolty et al. 2006).

    Genuinely different mechanism from PLV (17) and Coherence (28): those
    measure coupling between channels at the SAME frequency. PAC measures
    coupling within a channel between DIFFERENT frequencies , whether the
    amplitude of a fast oscillation (e.g. gamma) is modulated by the
    phase of a slow oscillation (e.g. theta), the classic "theta-gamma
    coupling" studied in cognitive EEG.

    For each (phase_band, amplitude_band) pair: bandpass to phase_band ->
    instantaneous phase via Hilbert; bandpass to amplitude_band ->
    instantaneous amplitude via Hilbert; MVL = |mean(amplitude *
    exp(i*phase))| over time, per channel per trial.

    Default: 3 phase bands x 2 amplitude bands = 6 pairs/channel.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * n_phase_bands * n_amplitude_bands)
    """

    def __init__(self, specs: DataSpecs, hparams: PACHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq            = specs.sfreq
        self.phase_bands      = hparams.phase_bands
        self.amplitude_bands  = hparams.amplitude_bands

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        n_pairs  = len(self.phase_bands) * len(self.amplitude_bands)
        features = np.empty((n_trials, n_channels, n_pairs), dtype=np.float32)

        pair_idx = 0
        for p_lo, p_hi in self.phase_bands:
            phase_filt = BandpassFilter(sfreq=self.sfreq, l_freq=p_lo, h_freq=p_hi)
            phase = np.angle(_hilbert(phase_filt.transform(X)))

            for a_lo, a_hi in self.amplitude_bands:
                amp_filt = BandpassFilter(sfreq=self.sfreq, l_freq=a_lo, h_freq=a_hi)
                amplitude = np.abs(_hilbert(amp_filt.transform(X)))

                z   = amplitude * np.exp(1j * phase)          # (n_trials, n_channels, n_times)
                mvl = np.abs(z.mean(axis=-1))                  # (n_trials, n_channels)
                features[:, :, pair_idx] = mvl
                pair_idx += 1

        return features.reshape(n_trials, -1)


def _hilbert(X: np.ndarray) -> np.ndarray:
    from scipy.signal import hilbert
    return hilbert(X, axis=-1)
