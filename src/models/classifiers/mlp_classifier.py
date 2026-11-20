# src/models/classifiers/mlp_classifier.py
import numpy as np
from typing import Optional, Tuple
from sklearn.neural_network import MLPClassifier as SKMLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.models.core.i_classifier import IClassifier


class MLPClassifier(IClassifier):
    """
    Small feed-forward neural network classifier (sklearn): the only
    non-linear, non-tree-based classifier in this family, useful as a check
    on whether a shallow neural net beats the linear/tree/distance-based
    classifiers already in the framework.
    scale: standardise the features (fit on the training data) before the model.

    Usage:
        clf = MLPClassifier(hidden_layer_sizes=(100,))
        clf.fit(features, y)
        preds = clf.predict(features)
    """

    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (100,),
        alpha:              float           = 0.0001,
        max_iter:           int             = 500,
        scale:              bool            = True,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha              = alpha
        self.max_iter           = max_iter
        self.scale              = scale
        self._label_encoder = LabelEncoder()
        self._pipeline: Optional[Pipeline] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # threadpool_limits(1): MLPClassifier's solver does hundreds of small
        # matmuls (one per iteration, hidden_layer_sizes-sized) - same root
        # cause as LDAClassifier/CSPEncoder's fix. Measured 6x-24x faster
        # unthreaded from 150 to 1000 features (200-800 trials); only ~1.09x
        # at 50 features, never a regression - see git history.
        self._pipeline = Pipeline([
            ('scaler', StandardScaler() if self.scale else 'passthrough'),
            ('mlp', SKMLPClassifier(
                hidden_layer_sizes=self.hidden_layer_sizes,
                alpha=self.alpha,
                max_iter=self.max_iter,
            )),
        ])
        y_enc = self._label_encoder.fit_transform(y)
        with threadpool_limits(limits=1):
            self._pipeline.fit(X, y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._pipeline.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._pipeline.predict_proba(X)

    def get_hyperparams(self) -> dict:
        return {
            'hidden_layer_sizes': self.hidden_layer_sizes,
            'alpha':              self.alpha,
            'max_iter':           self.max_iter,
            'scale':              self.scale,
        }

    def clone(self) -> 'MLPClassifier':
        return MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            max_iter=self.max_iter,
            scale=self.scale,
        )

    @property
    def name(self) -> str:
        return f'MLP(hidden_layer_sizes={self.hidden_layer_sizes})'
