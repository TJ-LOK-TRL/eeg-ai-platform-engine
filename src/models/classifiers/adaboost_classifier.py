# src/models/classifiers/adaboost_classifier.py
import numpy as np
from typing import Optional
from sklearn.ensemble import AdaBoostClassifier as SKAdaBoostClassifier
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class AdaBoostClassifier(IClassifier):
    """
    AdaBoost classifier (sklearn, decision-stump base estimators) —
    adaptive boosting, distinct from GradientBoosting/XGBoost's
    residual-fitting approach (reweights misclassified samples instead of
    fitting residuals).

    Usage:
        clf = AdaBoostClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 1.0):
        self.n_estimators  = n_estimators
        self.learning_rate = learning_rate
        self._label_encoder = LabelEncoder()
        self._clf: Optional[SKAdaBoostClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = SKAdaBoostClassifier(
            n_estimators=self.n_estimators,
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
        return {'n_estimators': self.n_estimators, 'learning_rate': self.learning_rate}

    def clone(self) -> 'AdaBoostClassifier':
        return AdaBoostClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate)

    @property
    def name(self) -> str:
        return f'AdaBoost(n_estimators={self.n_estimators}, learning_rate={self.learning_rate})'
