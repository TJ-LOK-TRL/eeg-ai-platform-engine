# src/models/core/base_encoder_wrapper.py
from abc import abstractmethod
from typing import Dict, Optional, TypeVar, Type
import numpy as np
from src.models.core.i_encoder import IEncoder

T = TypeVar('T', bound='BaseEncoderWrapper')


class BaseEncoderWrapper(IEncoder):
    """
    Base for all encoder wrappers (Decorator pattern).
    Wraps any IFeatureExtractor - no own specs/hparams.
    Subclasses define their own constructor args and override what they need.
    A subclass that changes what the inner encoder is fitted on, or how,
    overrides fit_transform() and fit_transform_from_trial_features() as well,
    so the inner encoder still gives its own training features.
    """

    def __init__(self, encoder: IEncoder):
        self.encoder   = encoder
        self.is_fitted = False

    # fit delegates to inner encoder by default - override to add behaviour
    def fit(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self.encoder.fit(X, y, X_val=X_val, y_val=y_val, **kwargs)
        self.is_fitted = True

    def fit_transform(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        features = self.encoder.fit_transform(X, y, X_val=X_val, y_val=y_val, **kwargs)
        self.is_fitted = True
        return features

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f'{self.__class__.__name__} is not fitted yet, call fit() first.')
        return self.encoder.extract_features(X)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return self.encoder.trial_features(X)

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        self.encoder.fit_from_trial_features(features_train, y_train)
        self.is_fitted = True

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f'{self.__class__.__name__} is not fitted yet, call fit() first.')
        return self.encoder.transform_from_trial_features(features)

    def fit_transform_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        features = self.encoder.fit_transform_from_trial_features(features_train, y_train)
        self.is_fitted = True
        return features

    def get_hyperparams(self) -> Dict:
        return self.encoder.get_hyperparams()
    
    def get_specs(self):
        return self.encoder.get_specs()

    @abstractmethod
    def clone(self: T) -> T: ...
    
    def save(self, path: str) -> None:
        """Abstract save method to be implemented by subclasses."""
        raise NotImplementedError(
            f"'{self.__class__.__name__}.save()' not yet implemented. "
            f"Cannot save to {path}."
        )

    @classmethod
    def load(cls: Type[T], path: str) -> T:
        """Abstract load method to be implemented by subclasses."""
        raise NotImplementedError(
            f"'{cls.__name__}.load()' not yet implemented. "
            f"Cannot load from {path}."
        )
    
    @property
    def name(self) -> str:
        return f'{self.__class__.__name__}({self.encoder.name})'