# src/models/wrappers/sliding_encoder.py
"""
SlidingEncoder — generic sliding-window wrapper for any encoder.

Generalizes the "sliding window + X" pattern (e.g. SlidingHjorthEncoder =
sliding window + Hjorth, SlidingRiemannianEncoder = sliding window +
Riemannian tangent space) to work with any IEncoder, instead of baking
windowing logic into each encoder individually. Splits each trial into
`n_windows` overlapping temporal windows, fits one independent instance
of the wrapped encoder per window (via encoder_factory), and concatenates
the per-window features. Mirrors FilterBankEncoder
(src/models/wrappers/filter_bank_encoder.py), which does the same thing
over frequency bands instead of time windows.

Usage:
    SlidingEncoder(
        encoder_factory=lambda: CSPEncoder(specs, CSPHParams()),
        n_windows=4,
        overlap=0.5,
    )
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.models.core.i_encoder import IEncoder


class SlidingEncoder(IEncoder):
    """
    trial_features()/fit_from_trial_features()/transform_from_trial_features()
    forward to the wrapped encoder's own split, per window, instead of calling
    its fit()/extract_features() directly - so wrapping an encoder that has a
    real split-independent precompute (e.g. RiemannianEncoder's per-trial
    covariance) in a SlidingEncoder still exposes that precompute for
    caching, window by window, instead of hiding it behind this wrapper's own
    fit()/extract_features(). See
    papers/mypapers/benchmark/analysis/HANDOFF_feature_cache.md.
    """

    def __init__(
        self,
        encoder_factory: Callable[[], IEncoder],
        n_windows: int   = 4,
        overlap:   float = 0.5,
    ):
        self.encoder_factory = encoder_factory
        self.n_windows       = n_windows
        self.overlap         = overlap
        self._window_slices: Optional[List[Tuple[int, int]]] = None
        self._encoders: List[IEncoder] = []
        self.is_fitted = False

    @staticmethod
    def compute_window_slices(n_times: int, n_windows: int, overlap: float) -> List[Tuple[int, int]]:
        n_w = n_windows
        if n_w <= 1:
            return [(0, n_times)]

        window_len = n_times / (1 + (n_w - 1) * (1 - overlap))
        step = window_len * (1 - overlap)

        slices: List[Tuple[int, int]] = []
        for i in range(n_w):
            start = int(round(i * step))
            end = min(int(round(start + window_len)), n_times)
            start = min(start, end - 1)
            slices.append((start, end))
        return slices

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self._encoders = []  # force fresh (unfitted) per-window encoders for this fit() call
        self.fit_from_trial_features(self.trial_features(X), y)
        self.is_fitted = True

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        self._encoders = []  # force fresh (unfitted) per-window encoders for this fit_transform() call
        features = self.fit_transform_from_trial_features(self.trial_features(X), y)
        self.is_fitted = True
        return features

    def _window_encoders(self, n_windows: int) -> List[IEncoder]:
        """One encoder per window, built on first use: an instance given trial features computed
        elsewhere (e.g. read from a cache) has not built them yet."""
        if not self._encoders:
            self._encoders = [self.encoder_factory() for _ in range(n_windows)]
        return self._encoders

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """Per-window trial_features() of the wrapped encoder - split-independent
        whenever the wrapped encoder's own trial_features() is (e.g. covariance
        estimators); identity otherwise. Returns (n_trials, n_windows, ...).
        Callable before fit() - lazily builds the per-window encoders/slices
        on first call (memoized), same as any other encoder's trial_features()."""
        if not self._encoders or self._window_slices is None:
            self._window_slices = self.compute_window_slices(X.shape[2], self.n_windows, self.overlap)
        per_window = [
            encoder.trial_features(X[:, :, start:end])
            for (start, end), encoder in zip(self._window_slices, self._window_encoders(len(self._window_slices)))
        ]
        return np.stack(per_window, axis=1)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        for i, encoder in enumerate(self._window_encoders(features_train.shape[1])):
            encoder.fit_from_trial_features(features_train[:, i], y_train)

    def fit_transform_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        parts = [
            encoder.fit_transform_from_trial_features(features_train[:, i], y_train)
            for i, encoder in enumerate(self._window_encoders(features_train.shape[1]))
        ]
        return np.concatenate(parts, axis=1)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        parts = [
            encoder.transform_from_trial_features(features[:, i])
            for i, encoder in enumerate(self._encoders)
        ]
        return np.concatenate(parts, axis=1)

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('SlidingEncoder must be fitted before extract_features().')
        return self.transform_from_trial_features(self.trial_features(X))

    def get_hyperparams(self) -> Dict:
        return {
            'n_windows': self.n_windows,
            'overlap':   self.overlap,
            'inner':     self.encoder_factory().get_hyperparams(),
        }

    def get_specs(self):
        return self.encoder_factory().get_specs()

    def clone(self) -> 'SlidingEncoder':
        return SlidingEncoder(
            encoder_factory=self.encoder_factory,
            n_windows=self.n_windows,
            overlap=self.overlap,
        )

    @property
    def name(self) -> str:
        return f'Sliding({self.encoder_factory().name}, {self.n_windows}w)'
