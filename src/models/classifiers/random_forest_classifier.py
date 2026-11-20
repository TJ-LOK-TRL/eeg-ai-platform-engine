# src/models/classifiers/random_forest_classifier.py
import numpy as np
from typing import Optional
from sklearn.ensemble import RandomForestClassifier as SKRandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class RandomForestClassifier(IClassifier):
    """
    Random Forest classifier.
    Implements IClassifier — pair with EncoderClassifierWrapper.

    Usage:
        clf = RandomForestClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, n_estimators: int = 200, max_depth: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth    = max_depth
        self._label_encoder = LabelEncoder()
        self._clf: Optional[SKRandomForestClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = SKRandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
        )
        y_enc = self._label_encoder.fit_transform(y)
        self._clf.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._clf.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'n_estimators': self.n_estimators, 'max_depth': self.max_depth}

    def clone(self) -> 'RandomForestClassifier':
        return RandomForestClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth)

    @property
    def name(self) -> str:
        return f'RandomForest(n_estimators={self.n_estimators}, max_depth={self.max_depth})'
