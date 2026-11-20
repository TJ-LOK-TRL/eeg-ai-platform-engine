# src/models/encoders/dfa_encoder.py
import numpy as np
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class DFAHParams(BaseHParams):
    min_window: int = 8    # shortest detrending window (samples)
    max_window: int = 128  # longest detrending window (samples) - trial is ~853 samples
    n_scales:   int = 12   # number of log-spaced window sizes tested


class DFAEncoder(BaseEncoder[DFAHParams]):
    """
    Detrended Fluctuation Analysis (DFA) feature extractor.

    Genuinely different algorithm from FractalDimensionEncoder (30,
    Higuchi/Katz/Petrosian - curve-length/box-counting based): DFA
    quantifies long-range temporal correlation (self-similarity across
    scales, a generalization of the Hurst exponent that also works on
    non-stationary signals) via detrended fluctuation analysis (Peng et
    al. 1994) - integrate the signal, split into windows of size n,
    remove a local linear trend per window, measure the RMS of the
    residual, and fit how that RMS scales with n on a log-log plot. The
    slope (alpha) is the DFA scaling exponent: ~0.5 for uncorrelated
    noise, ~1.0 for 1/f ("pink") noise, ~1.5 for a random walk -
    genuinely different information from Higuchi's curve-length slope,
    even though both are single-number "complexity" summaries.

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels)  -- one DFA exponent per channel
    """

    def __init__(self, specs: DataSpecs, hparams: DFAHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.min_window = hparams.min_window
        self.max_window = hparams.max_window
        self.n_scales   = hparams.n_scales

    def _dfa_alpha(self, signal: np.ndarray) -> float:
        y = np.cumsum(signal - signal.mean())
        n = len(y)

        max_w = min(self.max_window, n // 4)
        window_sizes = np.unique(
            np.logspace(np.log10(self.min_window), np.log10(max_w), self.n_scales).astype(int)
        )
        window_sizes = window_sizes[window_sizes >= 4]
        if len(window_sizes) < 2:
            return 0.0

        log_n: list = []
        log_f: list = []
        for w in window_sizes:
            n_segments = n // w
            if n_segments < 1:
                continue
            segments = y[:n_segments * w].reshape(n_segments, w)  # (n_segments, w)

            # vectorized per-segment linear detrend (closed-form OLS, fixed x-axis
            # per window size — avoids one np.polyfit() call per segment, which
            # dominated runtime: ~29x speedup measured on real EEG data).
            x_axis = np.arange(w, dtype=np.float64)
            x_mean = x_axis.mean()
            sxx    = np.sum((x_axis - x_mean) ** 2)

            y_mean = segments.mean(axis=1, keepdims=True)               # (n_segments, 1)
            sxy    = ((x_axis - x_mean) * (segments - y_mean)).sum(axis=1)  # (n_segments,)
            slope  = sxy / sxx
            intercept = y_mean.squeeze(axis=1) - slope * x_mean

            trend    = intercept[:, None] + slope[:, None] * x_axis[None, :]
            rms_vals = np.sqrt(np.mean((segments - trend) ** 2, axis=1))

            f_n = np.sqrt(np.mean(rms_vals ** 2))
            if f_n > 0:
                log_n.append(np.log10(w))
                log_f.append(np.log10(f_n))

        if len(log_n) < 2:
            return 0.0
        return float(np.polyfit(log_n, log_f, 1)[0])

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        n_trials, n_channels, _ = X.shape
        features = np.zeros((n_trials, n_channels), dtype=np.float32)
        for i, trial in enumerate(X):
            for j, channel in enumerate(trial):
                features[i, j] = self._dfa_alpha(channel.astype(np.float64))
        return features
