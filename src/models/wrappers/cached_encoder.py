# src/models/wrappers/cached_encoder.py
import numpy as np
import hashlib
from typing import Tuple
from joblib import Memory
from src.models.core.i_encoder import IEncoder
from src.models.core.base_encoder_wrapper import BaseEncoderWrapper


class CachedEncoder(BaseEncoderWrapper):
    """
    Wraps any IFeatureExtractor and caches extracted features to disk via joblib.
    Cache key includes both X content and encoder hyperparams - safe to use
    with multiple encoder configurations on the same data.

    Usage:
        CachedEncoder(RiemannianEncoder())
        CachedEncoder(RiemannianEncoder(band_mode=True), cache_dir='.cache/riemannian')
    """

    def __init__(
        self, 
        encoder: IEncoder, 
        cache_dir: str = '.cache/encoders'
    ):
        super().__init__(encoder=encoder)
        self.cache_dir = cache_dir
        self._memory   = Memory(location=cache_dir, verbose=0)
        self._fit_hash: str = ''

        # wrap the two expensive methods with joblib cache - ignore='self' so
        # joblib doesn't try to pickle/hash the wrapped encoder itself (breaks
        # for encoders holding non-trivially-picklable state after fit, e.g.
        # kymatio's torch Scattering1D); the explicit fit_hash/data_hash
        # already make the cache key unique per (data, config).
        self._cached_fit           = self._memory.cache(self._fit_encoder, ignore=['self'])
        self._cached_fit_transform = self._memory.cache(self._fit_transform_encoder, ignore=['self'])
        self._cached_extract       = self._memory.cache(self._extract, ignore=['self'])
        # note: _fit_encoder's return value (the fitted encoder itself) can't
        # be disk-cached for encoders holding non-picklable fitted state
        # (e.g. WaveletScatteringEncoderV2's torch kymatio.Scattering1D) -
        # joblib falls back to recomputing it in-memory each call (harmless,
        # `fit()` is cheap for those encoders; the expensive step is always
        # `extract_features`, cached via `_cached_extract` above, whose
        # output is a plain ndarray and always picklable).

    def _hash(self, X: np.ndarray) -> str:
        """Hash X content + encoder hyperparams — unique per (data, config) pair."""
        params_str: str = str(sorted(self.encoder.get_hyperparams().items()))
        content:    bytes = X.tobytes() + params_str.encode()
        return hashlib.md5(content).hexdigest()[:12]

    def _fit_encoder(
        self,
        X:         np.ndarray,
        y:         np.ndarray,
        fit_hash:  str,         # included so joblib keys on it
    ) -> IEncoder:
        """Fit the encoder and return it - joblib caches the result."""
        self.encoder.fit(X, y)
        return self.encoder

    def _fit_transform_encoder(
        self,
        X:         np.ndarray,
        y:         np.ndarray,
        fit_hash:  str,         # included so joblib keys on it
    ) -> Tuple[IEncoder, np.ndarray]:
        """Fit the encoder and return it with the training features - joblib caches the result."""
        features = self.encoder.fit_transform(X, y)
        return self.encoder, features

    def _extract(
        self,
        X:         np.ndarray,
        fit_hash:  str,         # ties extraction cache to the fit that produced it
        data_hash: str,         # ties extraction cache to this specific X
    ) -> np.ndarray:
        """Extract features - joblib caches the result."""
        return self.encoder.extract_features(X)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self._fit_hash         = self._hash(X)
        self.encoder: IEncoder = self._cached_fit(X, y, fit_hash=self._fit_hash)
        self.is_fitted         = True

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        self._fit_hash         = self._hash(X)
        self.encoder, features = self._cached_fit_transform(X, y, fit_hash=self._fit_hash)
        self.is_fitted         = True
        return features

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('CachedEncoder must be fitted before extract_features().')
        data_hash: str = self._hash(X)
        return self._cached_extract(X, fit_hash=self._fit_hash, data_hash=data_hash)

    def clone(self) -> 'CachedEncoder':
        return CachedEncoder(
            encoder=self.encoder.clone(),
            cache_dir=self.cache_dir,
        )

    @property
    def name(self) -> str:
        return f'Cached({self.encoder.name})'