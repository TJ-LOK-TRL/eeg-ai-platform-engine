# src/models/classifiers/bagging_classifier.py
import numpy as np
from typing import Optional
from sklearn.ensemble import BaggingClassifier as SKBaggingClassifier
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class BaggingClassifier(IClassifier):
    """
    Bagging classifier (sklearn, decision-tree base estimators) —
    bootstrap aggregation without the extra randomized-split step of
    RandomForest/ExtraTrees, useful as a check on how much of those
    ensembles' behaviour comes from bagging alone vs. split randomization.

    Usage:
        clf = BaggingClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, n_estimators: int = 100, max_samples: float = 1.0):
        self.n_estimators = n_estimators
        self.max_samples  = max_samples
        self._label_encoder = LabelEncoder()
        self._clf: Optional[SKBaggingClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = SKBaggingClassifier(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
        )
        y_enc = self._label_encoder.fit_transform(y)
        self._clf.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._clf.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'n_estimators': self.n_estimators, 'max_samples': self.max_samples}

    def clone(self) -> 'BaggingClassifier':
        return BaggingClassifier(n_estimators=self.n_estimators, max_samples=self.max_samples)

    @property
    def name(self) -> str:
        return f'Bagging(n_estimators={self.n_estimators}, max_samples={self.max_samples})'
