# src/models/classifiers/extra_trees_classifier.py
import numpy as np
from typing import Optional
from sklearn.ensemble import ExtraTreesClassifier as SKExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class ExtraTreesClassifier(IClassifier):
    """
    Extremely Randomized Trees classifier (sklearn) — like RandomForest but
    splits are chosen randomly instead of by best-split search, usually
    faster and less prone to overfitting on high-dimensional features.
    Implements IClassifier — pair with EncoderClassifierWrapper.

    Usage:
        clf = ExtraTreesClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, n_estimators: int = 200, max_depth: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth    = max_depth
        self._label_encoder = LabelEncoder()
        self._clf: Optional[SKExtraTreesClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = SKExtraTreesClassifier(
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

    def clone(self) -> 'ExtraTreesClassifier':
        return ExtraTreesClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth)

    @property
    def name(self) -> str:
        return f'ExtraTrees(n_estimators={self.n_estimators}, max_depth={self.max_depth})'
