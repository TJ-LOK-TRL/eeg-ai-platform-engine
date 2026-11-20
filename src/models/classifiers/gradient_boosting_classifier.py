# src/models/classifiers/gradient_boosting_classifier.py
import numpy as np
from typing import Optional
from sklearn.ensemble import GradientBoostingClassifier as SKGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class GradientBoostingClassifier(IClassifier):
    """
    Gradient Boosting classifier (sklearn).
    Implements IClassifier — pair with EncoderClassifierWrapper.

    Usage:
        clf = GradientBoostingClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, n_estimators: int = 100, max_depth: int = 3, learning_rate: float = 0.1):
        self.n_estimators  = n_estimators
        self.max_depth     = max_depth
        self.learning_rate = learning_rate
        self._label_encoder = LabelEncoder()
        self._clf: Optional[SKGradientBoostingClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = SKGradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
        )
        y_enc = self._label_encoder.fit_transform(y)
        self._clf.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._clf.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {
            'n_estimators':  self.n_estimators,
            'max_depth':     self.max_depth,
            'learning_rate': self.learning_rate,
        }

    def clone(self) -> 'GradientBoostingClassifier':
        return GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
        )

    @property
    def name(self) -> str:
        return f'GradientBoosting(n_estimators={self.n_estimators}, max_depth={self.max_depth})'
