from abc import ABC, abstractmethod
import numpy as np

class IPredictable(ABC):
    """
    Contract for full models - extends IFeatureExtractor with predict.
    Used by NNWrapper, DecisionLevelFusion, and any model that classifies.
    """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f'{self.__class__.__name__} does not implement predict_proba().'
        )

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))
    