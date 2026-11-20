# src/models/encoders/wavelet_packet_encoder.py
import numpy as np
from typing import List
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class WaveletPacketHParams(BaseHParams):
    wavelet: str = 'db4'
    level:   int = 3  # full binary tree depth -> 2**level nodes/channel


class WaveletPacketEncoder(BaseEncoder[WaveletPacketHParams]):
    """
    Wavelet Packet Decomposition feature extractor.

    Genuinely different from DWTEncoder (18): DWT only decomposes the
    APPROXIMATION coefficients at each level (a cascade down one branch
    of the tree, `level + 1` bands total), discarding further detail
    beyond the first split. Wavelet packets decompose BOTH the
    approximation AND detail coefficients at every level (a full binary
    tree, `2**level` equal-width frequency bands at the deepest level),
    capturing finer frequency resolution in the higher-frequency bands
    that DWT's cascade never subdivides.

    `level` defaults to 3 (8 bands/channel) rather than DWT's original
    default of 5 - DWT's own default (5 levels, 30 features/channel) was
    found to be over-parameterized for this study's sample size (88/90:
    levels=2, 12 features/channel, won), and a full wavelet-packet tree
    at level 5 would have 32 bands/channel (192 features/channel with
    the same 6-stat set) - starting shallower avoids repeating that
    mistake before any optimization.

    Same 6 features per node as DWTEncoder (band_power, mean_abs,
    waveform_length, rms, std, fractal_length) for direct comparability.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * 2**level * 6)
    """

    def __init__(self, specs: DataSpecs, hparams: WaveletPacketHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.wavelet = hparams.wavelet
        self.level   = hparams.level

    def _extract_trial(self, trial: np.ndarray) -> np.ndarray:
        import pywt
        channel_features: List[np.ndarray] = []

        for channel in trial:
            wp = pywt.WaveletPacket(
                data=channel.astype(np.float64), wavelet=self.wavelet,
                mode='symmetric', maxlevel=self.level,
            )
            nodes = wp.get_level(self.level, order='freq')

            node_features: List[float] = []
            for node in nodes:
                coef = node.data
                band_power      = float(np.sum(coef ** 2))
                mean_abs        = float(np.mean(np.abs(coef)))
                waveform_length = float(np.sum(np.abs(np.diff(coef))))
                rms             = float(np.sqrt(np.mean(coef ** 2)))
                std             = float(np.std(coef))
                fractal_length  = waveform_length / (len(coef) + 1e-8)
                node_features.extend([
                    band_power, mean_abs, waveform_length, rms, std, fractal_length
                ])
            channel_features.append(np.array(node_features))

        return np.concatenate(channel_features)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return np.array([
            self._extract_trial(trial) for trial in X
        ], dtype=np.float32)
