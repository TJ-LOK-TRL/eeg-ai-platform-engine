# src/models/core/i_feature_extractor.py
from abc import ABC, abstractmethod
from typing import TypeVar
import numpy as np

T = TypeVar('T', bound='IFeatureExtractor')

class IFeatureExtractor(ABC):
    """
    Minimal contract for anything that can fit and extract features.
    Shared by encoders, encoder wrappers, and full models (NNs).
    """

    @abstractmethod
    def extract_features(self, X: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def clone(self: T) -> T: ...

    @property
    @abstractmethod
    def name(self) -> str:...