# src/models/classifiers/lda_classifier.py
import numpy as np
from typing import Optional
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from src.models.core.i_classifier import IClassifier


class LDAClassifier(IClassifier):
    """
    LDA classifier.
    Implements IClassifier — pair with EncoderClassifierWrapper.

    Usage:
        clf = LDAClassifier()
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(self, solver: str = 'svd', shrinkage: Optional[str] = None):
        self.solver    = solver
        self.shrinkage = shrinkage
        self._label_encoder = LabelEncoder()
        self._lda: Optional[LinearDiscriminantAnalysis] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # threadpool_limits(1): both 'svd' and 'eigen' solvers end in a
        # decomposition of a (n_features, n_features)-ish matrix - same root
        # cause as CSPEncoder/RiemannianEncoder's fix. Measured consistently
        # faster unthreaded at every feature count tried (50 to 1260
        # features): 48x, 4x, 9.3x respectively - not a scale-dependent
        # tradeoff like the earlier (mistaken, noise-driven) CSP reading.
        self._lda = LinearDiscriminantAnalysis(
            solver=self.solver,
            shrinkage=self.shrinkage,
        )
        y_enc = self._label_encoder.fit_transform(y)
        with threadpool_limits(limits=1):
            self._lda.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._lda.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._lda.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {'solver': self.solver, 'shrinkage': self.shrinkage}
    
    def clone(self) -> 'LDAClassifier':
        return LDAClassifier(solver=self.solver, shrinkage=self.shrinkage)

    @property
    def name(self) -> str:
        return f'LDA(solver={self.solver})'