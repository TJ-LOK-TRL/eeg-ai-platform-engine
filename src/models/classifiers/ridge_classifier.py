# src/models/classifiers/ridge_classifier.py
import numpy as np
from typing import Optional
from sklearn.linear_model import RidgeClassifier as SKRidgeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

from src.models.core.i_classifier import IClassifier


class RidgeClassifier(IClassifier):
    """
    Ridge (L2-regularized least-squares) classifier: a linear classifier
    like LDA/LogReg but fit via regularized least squares instead of a
    probabilistic/discriminant model, cheap even on high-dimensional features.
    scale: standardise the features (fit on the training data) before the model.

    Usage:
        clf = RidgeClassifier(alpha=1.0)
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, alpha: float = 1.0, scale: bool = True):
        self.alpha = alpha
        self.scale = scale
        self._label_encoder = LabelEncoder()
        self._pipeline: Optional[Pipeline] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipeline = Pipeline([
            ('scaler', StandardScaler() if self.scale else 'passthrough'),
            ('ridge', SKRidgeClassifier(alpha=self.alpha)),
        ])
        y_enc = self._label_encoder.fit_transform(y)
        self._pipeline.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._pipeline.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def get_hyperparams(self) -> dict:
        return {'alpha': self.alpha, 'scale': self.scale}

    def clone(self) -> 'RidgeClassifier':
        return RidgeClassifier(alpha=self.alpha, scale=self.scale)

    @property
    def name(self) -> str:
        return f'Ridge(alpha={self.alpha})'
