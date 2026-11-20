from abc import ABC, abstractmethod

import numpy as np
from typing import Any, Dict, Optional
from src.models.core.i_feature_extractor import IFeatureExtractor

class IEncoder(IFeatureExtractor, ABC):
    def fit(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        """Fit. Default no-op - override if fitting is needed."""
        pass

    def fit_transform(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Fit on the training trials X and return the features the next step
        learns from for them. Default: fit() then extract_features(X). An
        encoder may return other training features (e.g. out-of-fold ones);
        new trials still go through extract_features().
        """
        self.fit(X, y, X_val=X_val, y_val=y_val, **kwargs)
        return self.extract_features(X)

    def fit_info(self) -> Dict[str, Any]:
        """What the last fit decided from the training data (e.g. parameters a search chose); {} by default."""
        return {}

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Per-trial, split-independent transform of raw X (e.g. band-pass
        filtering, covariance estimation). Must not depend on y or on
        which other trials are present in X - safe to cache per trial and
        reuse across different train/test splits of the same data.
        Default: identity. Override only when fit()/extract_features()
        have an actual split-independent precompute worth caching (see
        FBCSPEncoder, RiemannianEncoder).
        """
        return X

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Split-dependent fit, given the trial_features() output for the
        training trials. Default: delegates to fit().
        """
        self.fit(features_train, y_train)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        """
        Split-dependent transform, given trial_features() output. Default:
        delegates to extract_features().
        """
        return self.extract_features(features)

    def fit_transform_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        """
        Split-dependent fit, given the trial_features() output for the
        training trials, returning the features the next step learns from
        for those trials. Default: fit_from_trial_features() then
        transform_from_trial_features() of the same trials.
        """
        self.fit_from_trial_features(features_train, y_train)
        return self.transform_from_trial_features(features_train)

    @abstractmethod
    def get_hyperparams(self) -> Dict: ...

    @abstractmethod
    def get_specs(self) -> Dict: ...