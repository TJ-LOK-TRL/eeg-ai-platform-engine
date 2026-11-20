# src/models/core/classifier.py
from typing import Any, Dict, TypeVar, Generic

import numpy as np
from sklearn.base import BaseEstimator
from abc import ABC, abstractmethod

T_CLS = TypeVar('T_CLS', bound='IClassifier')

class IClassifier(BaseEstimator, ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f'{self.__class__.__name__} does not implement predict_proba().'
        )

    def fit_info(self) -> Dict[str, Any]:
        """What the last fit decided from the training data (e.g. parameters a search chose); {} by default."""
        return {}

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Required by sklearn GridSearchCV when no scoring is specified."""
        return float(np.mean(self.predict(X) == y))
    
    @abstractmethod
    def get_hyperparams(self) -> Dict:
        """
        Return constructor kwargs as a plain dict.
        Must contain everything needed to reconstruct the model via from_hyperparams().

        Example:
            return {'solver': 'svd'}
        """
        pass

    @classmethod
    def from_hyperparams(cls: type[T_CLS], hyperparams: Dict) -> T_CLS:
        """
        Reconstruct instance from saved hyperparams.
        Default calls cls(**hyperparams) — override if construction is more complex.
        """
        return cls(**hyperparams)

    @abstractmethod
    def clone(self) -> T_CLS:...

    @property
    @abstractmethod
    def name(self) -> None:...