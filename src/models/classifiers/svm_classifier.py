# src/models/classifiers/svm_classifier.py
import numpy as np
from typing import Literal, Optional, Union
from sklearn.svm import SVC
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

from src.models.core.i_classifier import IClassifier


class SVMClassifier(IClassifier):
    """
    SVM classifier.
    scale: standardise the features (fit on the training data) before the model.

    Usage:
        clf = SVMClassifier(kernel='rbf', C=1.0)
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(
        self,
        kernel: Literal['linear', 'poly', 'rbf', 'sigmoid'] = 'rbf',
        C: float = 1.0,
        gamma: Union[Literal['scale', 'auto'], float] = 'scale',
        probability: bool = False,
        scale: bool = True,
    ):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        # Off by default: SVC's probability=True fits an internal 5-fold
        # Platt-scaling CV on top of the SVM fit, adding real cost. Turn it
        # on only when this classifier will be used with soft/weighted
        # voting in DecisionLevelFusion.
        self.probability = probability
        self.scale = scale
        self._label_encoder = LabelEncoder()
        self._pipeline: Optional[Pipeline] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipeline = Pipeline([
            ('scaler', StandardScaler() if self.scale else 'passthrough'),
            ('svm', SVC(kernel=self.kernel, C=self.C, gamma=self.gamma, probability=self.probability)),
        ])

        y_enc = self._label_encoder.fit_transform(y)
        self._pipeline.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._pipeline.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.probability:
            raise NotImplementedError(
                'SVMClassifier.predict_proba() requires probability=True at construction.'
            )
        return self._pipeline.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {
            'kernel': self.kernel,
            'C':      self.C,
            'gamma':  self.gamma,
            'probability': self.probability,
            'scale':  self.scale,
        }

    def clone(self) -> 'SVMClassifier':
        return SVMClassifier(kernel=self.kernel, C=self.C, gamma=self.gamma, probability=self.probability, scale=self.scale)

    @property
    def name(self) -> str:
        return f'SVM(kernel={self.kernel}, C={self.C})'