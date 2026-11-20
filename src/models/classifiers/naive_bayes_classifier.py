# src/models/classifiers/naive_bayes_classifier.py
import numpy as np
from typing import Optional
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier


class NaiveBayesClassifier(IClassifier):
    """
    Gaussian Naive Bayes classifier.
    Implements IClassifier — pair with EncoderClassifierWrapper.

    Usage:
        clf = NaiveBayesClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing
        self._label_encoder = LabelEncoder()
        self._clf: Optional[GaussianNB] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = GaussianNB(var_smoothing=self.var_smoothing)
        y_enc = self._label_encoder.fit_transform(y)
        self._clf.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._clf.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'var_smoothing': self.var_smoothing}

    def clone(self) -> 'NaiveBayesClassifier':
        return NaiveBayesClassifier(var_smoothing=self.var_smoothing)

    @property
    def name(self) -> str:
        return f'NaiveBayes(var_smoothing={self.var_smoothing})'
