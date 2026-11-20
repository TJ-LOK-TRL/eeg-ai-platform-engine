# src/models/feature_steps/standard_scaling.py
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.models.feature_steps.base_feature_step import BaseFeatureStep


class StandardScaling(BaseFeatureStep):
    """Standardises every feature to zero mean and unit variance (sklearn's StandardScaler)."""

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = with_mean
        self.with_std  = with_std

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> 'StandardScaling':
        self._scaler = StandardScaler(with_mean=self.with_mean, with_std=self.with_std).fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._scaler.transform(X)
