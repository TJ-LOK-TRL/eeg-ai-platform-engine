# src/models/classifiers/knn_classifier.py
import numpy as np
from typing import Optional
from sklearn.neighbors import KNeighborsClassifier as SKKNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

from src.models.core.i_classifier import IClassifier


class KNNClassifier(IClassifier):
    """
    k-Nearest Neighbours classifier.
    scale: standardise the features (fit on the training data) before the model.

    Usage:
        clf = KNNClassifier(n_neighbors=5)
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, n_neighbors: int = 5, weights: str = 'uniform', scale: bool = True):
        self.n_neighbors = n_neighbors
        self.weights     = weights
        self.scale       = scale
        self._label_encoder = LabelEncoder()
        self._pipeline: Optional[Pipeline] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipeline = Pipeline([
            ('scaler', StandardScaler() if self.scale else 'passthrough'),
            ('knn', SKKNeighborsClassifier(n_neighbors=self.n_neighbors, weights=self.weights)),
        ])
        y_enc = self._label_encoder.fit_transform(y)
        self._pipeline.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._pipeline.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._pipeline.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'n_neighbors': self.n_neighbors, 'weights': self.weights, 'scale': self.scale}

    def clone(self) -> 'KNNClassifier':
        return KNNClassifier(n_neighbors=self.n_neighbors, weights=self.weights, scale=self.scale)

    @property
    def name(self) -> str:
        return f'KNN(n_neighbors={self.n_neighbors}, weights={self.weights})'
