# src/models/wrappers/dimensionality_reducer_encoder.py
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from src.models.core.base_encoder_wrapper import BaseEncoderWrapper
from src.models.core.i_encoder import IEncoder


class DimensionalityReducerEncoder(BaseEncoderWrapper):
    """
    Wraps any IFeatureExtractor and applies PCA over channels before
    extraction. PCA is fitted only on X_train — no leakage.

    Input: standard EEG shape (n_trials, n_channels, n_times). PCA is
    applied over the channel dimension, reducing n_channels -> n_components.

    For a filter-bank version, wrap the inner encoder in
    src.models.wrappers.filter_bank_encoder.FilterBankEncoder instead —
    this class only handles the plain 3D case.

    Usage:
        DimensionalityReducerEncoder(encoder=RiemannianEncoder(specs, hparams), n_components=32)
    """

    def __init__(self, encoder: IEncoder, n_components: int = 32):
        super().__init__(encoder=encoder)
        self.n_components = n_components
        self._pca: PCA = None

    def _fit_pca(self, X: np.ndarray) -> None:
        """Fit PCA on X_train — channel dimension only."""
        # threadpool_limits(1): PCA's SVD is a small-matrix decomposition -
        # same root cause as LDAClassifier/CSPEncoder's fix. Measured 2.6x
        # to 37.7x faster unthreaded (confirmed with interleaved
        # measurement) across every scale tested, from 50 to 1000 channels
        # (200-800 trials) - see git history.
        X_2d: np.ndarray = X.transpose(0, 2, 1).reshape(-1, X.shape[1])
        self._pca = PCA(n_components=self.n_components)
        with threadpool_limits(limits=1):
            self._pca.fit(X_2d)

    def _apply_pca(self, X: np.ndarray) -> np.ndarray:
        """Transform X using fitted PCA — safe for train and test."""
        n_trials: int     = X.shape[0]
        n_times:  int     = X.shape[2]
        X_2d: np.ndarray  = X.transpose(0, 2, 1).reshape(-1, X.shape[1])
        X_red: np.ndarray = self._pca.transform(X_2d)
        return X_red.reshape(n_trials, n_times, self.n_components).transpose(0, 2, 1)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self._fit_pca(X)
        X_reduced: np.ndarray = self._apply_pca(X)
        self.encoder.fit(X_reduced, y, **kwargs)
        self.is_fitted = True

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        self._fit_pca(X)
        features = self.encoder.fit_transform(self._apply_pca(X), y, **kwargs)
        self.is_fitted = True
        return features

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(
                'DimensionalityReducerEncoder must be fitted before extract_features().'
            )
        return self.encoder.extract_features(self._apply_pca(X))

    # The PCA is fitted on the training trials, so nothing after it is split-independent:
    # the trial features are the trials themselves, and the PCA and the inner encoder
    # both run in the split-dependent fit and transform.
    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return X

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        self.fit(features_train, y_train)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return self.extract_features(features)

    def fit_transform_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        return self.fit_transform(features_train, y_train)

    def clone(self) -> 'DimensionalityReducerEncoder':
        return DimensionalityReducerEncoder(
            encoder=self.encoder.clone(),
            n_components=self.n_components,
        )

    @property
    def name(self) -> str:
        return f'PCA{self.n_components}({self.encoder.name})'