# src/models/encoders/fractal_dimension_encoder.py
import numpy as np
from dataclasses import dataclass

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class FractalDimensionHParams(BaseHParams):
    k_max: int = 10  # Higuchi: max time-delay tested, standard EEG range 6-20


class FractalDimensionEncoder(BaseEncoder[FractalDimensionHParams]):
    """
    Fractal Dimension feature extractor: 3 estimators per channel
    (Higuchi, Katz, Petrosian) - nonlinear signal-complexity measures,
    conceptually adjacent to Entropy/Hjorth but computed via a
    genuinely different route (curve-length / self-similarity scaling
    rather than spectral or moment-based statistics).

    Higuchi FD: slope of log(curve length at delay k) vs log(1/k), over
    k = 1..k_max - the classic, most EEG-validated of the three.
    Katz FD: closed-form ratio of total curve length to the largest
    single-step diameter.
    Petrosian FD: closed-form, driven by the number of sign changes in
    the first difference (a cheap proxy for signal "roughness").

    Input:  (n_trials, n_channels, n_times)
    Output: (n_trials, n_channels * 3)
    """

    def __init__(self, specs: DataSpecs, hparams: FractalDimensionHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.k_max = hparams.k_max

    def _higuchi_fd(self, ch: np.ndarray) -> float:
        N = len(ch)
        Lk = np.empty(self.k_max, dtype=np.float64)

        for k in range(1, self.k_max + 1):
            Lmk = np.empty(k, dtype=np.float64)
            for m in range(k):
                idx = np.arange(m, N, k)
                if len(idx) < 2:
                    Lmk[m] = 0.0
                    continue
                diffs = np.abs(np.diff(ch[idx])).sum()
                norm  = (N - 1) / (((len(idx) - 1) * k) + 1e-8)
                Lmk[m] = diffs * norm / k
            Lk[k - 1] = Lmk.mean()

        log_k  = np.log(1.0 / np.arange(1, self.k_max + 1))
        log_Lk = np.log(Lk + 1e-8)
        slope  = np.polyfit(log_k, log_Lk, 1)[0]
        return float(slope)

    def _katz_fd(self, ch: np.ndarray) -> float:
        diffs = np.diff(ch)
        L = np.sum(np.sqrt(1 + diffs ** 2))          # total curve length
        d = np.max(np.sqrt((np.arange(len(ch)) - 0) ** 2 + (ch - ch[0]) ** 2))
        n = len(ch) - 1
        return float(np.log10(n) / (np.log10(n) + np.log10(d / (L + 1e-8) + 1e-8)))

    def _petrosian_fd(self, ch: np.ndarray) -> float:
        diffs = np.diff(ch)
        n_sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))
        N = len(ch)
        return float(
            np.log10(N) / (
                np.log10(N) + np.log10(N / (N + 0.4 * n_sign_changes) + 1e-8)
            )
        )

    def _extract_channel(self, ch: np.ndarray) -> np.ndarray:
        ch64 = ch.astype(np.float64)
        return np.array([
            self._higuchi_fd(ch64),
            self._katz_fd(ch64),
            self._petrosian_fd(ch64),
        ], dtype=np.float32)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return np.array([
            np.concatenate([self._extract_channel(trial[ch]) for ch in range(trial.shape[0])])
            for trial in X
        ], dtype=np.float32)
