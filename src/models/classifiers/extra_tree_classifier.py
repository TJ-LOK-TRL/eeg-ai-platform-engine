# src/models/classifiers/extra_tree_classifier.py
import numpy as np
from typing import Optional
from sklearn.tree import ExtraTreeClassifier as SKExtraTreeClassifier
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class ExtraTreeClassifier(IClassifier):
    """
    A single extremely randomized tree (sklearn.tree.ExtraTreeClassifier): split
    features and thresholds are drawn at random, so random_state picks the tree.

    Usage:
        clf = ExtraTreeClassifier(random_state=7)
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, max_depth: Optional[int] = None, random_state: int = 42):
        self.max_depth    = max_depth
        self.random_state = random_state
        self._label_encoder = LabelEncoder()
        self._clf: Optional[SKExtraTreeClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = SKExtraTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)
        y_enc = self._label_encoder.fit_transform(y)
        self._clf.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._clf.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'max_depth': self.max_depth, 'random_state': self.random_state}

    def clone(self) -> 'ExtraTreeClassifier':
        return ExtraTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)

    @property
    def name(self) -> str:
        return f'ExtraTree(max_depth={self.max_depth}, random_state={self.random_state})'
