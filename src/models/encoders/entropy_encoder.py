# src/models/encoders/entropy_encoder.py
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple
from scipy.signal import welch

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder

# (fmin_hz, fmax_hz)
_DEFAULT_BANDS: list[tuple[float, float]] = [
    (0.5,  4.0),   # delta
    (4.0,  8.0),   # theta
    (8.0,  13.0),  # alpha
    (13.0, 30.0),  # beta
    (30.0, 45.0),  # gamma
]


@dataclass
class EntropyHParams(BaseHParams):
    bands: List[Tuple[float, float]] = field(default_factory=lambda: _DEFAULT_BANDS)


class EntropyEncoder(BaseEncoder[EntropyHParams]):
    """
    Entropy-based feature extractor.

    Per channel extracts 2 + n_bands features:
      [0]  spectral_entropy — Shannon entropy of the Welch PSD
      [1]  approx_entropy   — std of first differences (proxy for ApEn)
      [2:] band entropy in each of hparams.bands (default: delta, theta,
           alpha, beta, gamma, 0.5 to 45 Hz)

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * (2 + n_bands))
    """

    def __init__(self, specs: DataSpecs, hparams: EntropyHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.sfreq: float = specs.sfreq

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _welch(self, ch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shared Welch PSD — called once per channel to avoid duplication."""
        freqs, psd = welch(
            ch.astype(np.float64),
            fs=self.sfreq,
            nperseg=min(256, len(ch)),
        )
        return freqs, psd

    def _spectral_entropy(self, psd: np.ndarray) -> float:
        """Shannon entropy of the normalised power spectrum."""
        p: np.ndarray = psd / (psd.sum() + 1e-8)
        return float(-np.sum(p * np.log(p + 1e-8)))

    def _band_entropy(
        self,
        freqs: np.ndarray,
        psd:   np.ndarray,
    ) -> np.ndarray:
        """Per-band Shannon entropy; returns shape (n_bands,)."""
        entropies: list[float] = []
        for fmin, fmax in self.hparams.bands:
            mask: np.ndarray = (freqs >= fmin) & (freqs < fmax)
            if mask.any():
                p: np.ndarray = psd[mask] / (psd[mask].sum() + 1e-8)
                entropies.append(float(-np.sum(p * np.log(p + 1e-8))))
            else:
                entropies.append(0.0)
        return np.array(entropies, dtype=np.float64)

    def _extract_channel(self, ch: np.ndarray) -> np.ndarray:
        """
        Extract all features for one channel signal.
        ch:     (n_times,)
        returns (2 + n_bands,) float32
        """
        freqs, psd = self._welch(ch)
        spec_ent:   float      = self._spectral_entropy(psd)
        approx_ent: float      = float(np.std(np.diff(ch)))
        band_ent:   np.ndarray = self._band_entropy(freqs, psd)
        return np.array([spec_ent, approx_ent, *band_ent], dtype=np.float32)

    # ------------------------------------------------------------------
    # BaseEncoder interface
    # ------------------------------------------------------------------

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        X:       (n_trials, n_channels, n_times)
        returns: (n_trials, n_channels * (2 + n_bands))
        """
        return np.array(
            [
                np.concatenate([
                    self._extract_channel(trial[ch])
                    for ch in range(trial.shape[0])
                ])
                for trial in X
            ],
            dtype=np.float32,
        )