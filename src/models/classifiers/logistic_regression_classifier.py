# src/models/classifiers/logistic_regression_classifier.py
import numpy as np
from typing import Optional
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

from src.models.core.i_classifier import IClassifier


class LogisticRegressionClassifier(IClassifier):
    """
    Logistic Regression classifier.
    Discriminative linear classifier — unlike LDA it doesn't assume equal
    class covariances, so it's a useful complement to LDAClassifier.
    scale: standardise the features (fit on the training data) before the model.

    Usage:
        clf = LogisticRegressionClassifier(C=1.0)
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, C: float = 1.0, penalty: str = 'l2', max_iter: int = 1000, scale: bool = True):
        self.C        = C
        self.penalty  = penalty
        self.max_iter = max_iter
        self.scale    = scale
        self._label_encoder = LabelEncoder()
        self._pipeline: Optional[Pipeline] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipeline = Pipeline([
            ('scaler', StandardScaler() if self.scale else 'passthrough'),
            ('logreg', LogisticRegression(C=self.C, penalty=self.penalty, max_iter=self.max_iter)),
        ])
        y_enc = self._label_encoder.fit_transform(y)
        self._pipeline.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._pipeline.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._pipeline.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'C': self.C, 'penalty': self.penalty, 'max_iter': self.max_iter, 'scale': self.scale}

    def clone(self) -> 'LogisticRegressionClassifier':
        return LogisticRegressionClassifier(C=self.C, penalty=self.penalty, max_iter=self.max_iter, scale=self.scale)

    @property
    def name(self) -> str:
        return f'LogisticRegression(C={self.C}, penalty={self.penalty})'
