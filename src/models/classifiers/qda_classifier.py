# src/models/classifiers/qda_classifier.py
import numpy as np
from typing import Optional
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from src.models.core.i_classifier import IClassifier


class QDAClassifier(IClassifier):
    """
    Quadratic Discriminant Analysis classifier — like LDA but allows a
    separate covariance matrix per class instead of a shared one, useful
    complement to LDAClassifier to check whether the equal-covariance
    assumption costs accuracy on this data.

    Usage:
        clf = QDAClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, reg_param: float = 0.0):
        self.reg_param = reg_param
        self._label_encoder = LabelEncoder()
        self._qda: Optional[QuadraticDiscriminantAnalysis] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # threadpool_limits(1): QDA does an SVD per class covariance matrix -
        # same root cause as LDAClassifier/CSPEncoder. Measured (median of
        # 5 runs) 88x faster at 50 features, 42x at 500 features, unthreaded.
        self._qda = QuadraticDiscriminantAnalysis(reg_param=self.reg_param)
        y_enc = self._label_encoder.fit_transform(y)
        with threadpool_limits(limits=1):
            self._qda.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._qda.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._qda.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'reg_param': self.reg_param}

    def clone(self) -> 'QDAClassifier':
        return QDAClassifier(reg_param=self.reg_param)

    @property
    def name(self) -> str:
        return f'QDA(reg_param={self.reg_param})'
