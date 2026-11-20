# src/models/wrappers/filter_bank_encoder.py
"""
FilterBankEncoder — generic filter-bank wrapper for any encoder.

Generalizes the "filter bank + X" pattern (FBCSP = filter bank + CSP) to
work with any IEncoder, instead of baking band-decomposition into each
encoder individually. Splits X into frequency bands (via
FilterBankTransform, src/preprocessing/transforms/filtering.py), fits one
independent instance of the wrapped encoder per band, and concatenates
the per-band features.

Usage:
    FilterBankEncoder(
        encoder_factory=lambda: RiemannianEncoder(specs, RiemannianHParams()),
        bands=[(4, 8), (8, 12), ...],
        sfreq=256.0,
    )
"""

from typing import Callable, Dict, List, Tuple

import numpy as np

from src.models.core.i_encoder import IEncoder
from src.preprocessing.transforms.filtering import FilterBankTransform


class FilterBankEncoder(IEncoder):
    """
    trial_features()/fit_from_trial_features()/transform_from_trial_features()
    forward to the wrapped encoder's own split, per band, instead of calling
    its fit()/extract_features() directly - so wrapping an encoder that has a
    real split-independent precompute (e.g. RiemannianEncoder's per-trial
    covariance) in a FilterBankEncoder still exposes that precompute for
    caching, band by band, instead of hiding it behind this wrapper's own
    fit()/extract_features(). See
    papers/mypapers/benchmark/analysis/HANDOFF_feature_cache.md.
    """

    def __init__(
        self,
        encoder_factory: Callable[[], IEncoder],
        bands: List[Tuple[float, float]],
        sfreq: float,
    ):
        self.encoder_factory = encoder_factory
        self.bands           = bands
        self.sfreq           = sfreq
        self._filterbank      = FilterBankTransform(bands=bands, sfreq=sfreq)
        self._encoders: List[IEncoder] = []
        self.is_fitted        = False

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self._encoders = []  # force fresh (unfitted) per-band encoders for this fit() call
        self.fit_from_trial_features(self.trial_features(X), y)
        self.is_fitted = True

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        self._encoders = []  # force fresh (unfitted) per-band encoders for this fit_transform() call
        features = self.fit_transform_from_trial_features(self.trial_features(X), y)
        self.is_fitted = True
        return features

    def _band_encoders(self) -> List[IEncoder]:
        """One encoder per band, built on first use: an instance given trial features computed
        elsewhere (e.g. read from a cache) has not built them yet."""
        if not self._encoders:
            self._encoders = [self.encoder_factory() for _ in self.bands]
        return self._encoders

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """Per-band trial_features() of the wrapped encoder - split-independent
        whenever the wrapped encoder's own trial_features() is (e.g. covariance
        estimators); identity otherwise. Returns (n_trials, n_bands, ...).
        Callable before fit() - lazily builds the per-band encoders on first
        call (memoized), same as any other encoder's trial_features()."""
        X_fb = self._filterbank.transform(X)  # (n_trials, n_bands, n_channels, n_times)
        per_band = [
            encoder.trial_features(X_fb[:, i, :, :])
            for i, encoder in enumerate(self._band_encoders())
        ]
        return np.stack(per_band, axis=1)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        for i, encoder in enumerate(self._band_encoders()):
            encoder.fit_from_trial_features(features_train[:, i], y_train)

    def fit_transform_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        parts = [
            encoder.fit_transform_from_trial_features(features_train[:, i], y_train)
            for i, encoder in enumerate(self._band_encoders())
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
            raise RuntimeError('FilterBankEncoder must be fitted before extract_features().')
        return self.transform_from_trial_features(self.trial_features(X))

    def get_hyperparams(self) -> Dict:
        return {
            'bands': self.bands,
            'sfreq': self.sfreq,
            'inner': self.encoder_factory().get_hyperparams(),
        }

    def get_specs(self):
        return self.encoder_factory().get_specs()

    def clone(self) -> 'FilterBankEncoder':
        return FilterBankEncoder(
            encoder_factory=self.encoder_factory,
            bands=self.bands,
            sfreq=self.sfreq,
        )

    @property
    def name(self) -> str:
        return f'FilterBank({self.encoder_factory().name}, {len(self.bands)}bands)'
