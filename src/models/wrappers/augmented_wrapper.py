# src/models/wrappers/augmented_wrapper.py
import numpy as np
from typing import Any, Dict, Optional
from src.augmentation.base import BaseAugmentation
from src.models.core.i_model import IModel


class AugmentedWrapper(IModel):
    """
    Wraps any IModel and applies a BaseAugmentation to X_train before fitting.
    Augmentation is never applied during predict or extract_features.
    """

    def __init__(self, model: IModel, augmentation: BaseAugmentation):
        super().__init__()
        self.model       = model
        self.augmentation = augmentation

    def fit(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        X_aug, y_aug = self.augmentation.transform(X, y)
        self.model.fit(X_aug, y_aug, X_val=X_val, y_val=y_val)
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def fit_info(self) -> Dict[str, Any]:
        return self.model.fit_info()

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        return self.model.extract_features(X)

    def clone(self) -> 'AugmentedWrapper':
        return AugmentedWrapper(
            model=self.model.clone(),
            augmentation=self.augmentation,
        )

    def get_hyperparams(self) -> dict:
        return self.model.get_hyperparams()
    
    def get_specs(self):
        return self.model.get_specs()

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str) -> 'AugmentedWrapper':
        raise NotImplementedError('AugmentedWrapper.load() not implemented.')

    @property
    def name(self) -> str:
        return f'Augmented({self.model.name}, {self.augmentation.__class__.__name__})'