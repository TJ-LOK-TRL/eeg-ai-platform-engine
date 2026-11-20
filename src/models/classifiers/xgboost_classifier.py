# src/models/classifiers/xgboost_classifier.py
import numpy as np
from typing import Optional
from xgboost import XGBClassifier
from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder
from src.models.core.i_classifier import IClassifier

class XGBoostClassifier(IClassifier):
    def __init__(
        self, 
        n_estimators: int = 100, 
        max_depth: int = 9, 
        learning_rate: int = 0.2
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._label_encoder = LabelEncoder()
        self._clf: Optional[XGBClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._clf = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            eval_metric='mlogloss',
        )
        y_enc = self._label_encoder.fit_transform(y)
        self._clf.fit(X.reshape(len(X), -1), y_enc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self._clf.predict(X.reshape(len(X), -1))
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X.reshape(len(X), -1))

    def get_hyperparams(self) -> dict:
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
        }
        
    def clone(self) -> 'XGBoostClassifier':
        return XGBoostClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
        )

    @property
    def name(self) -> str:
        return 'XGBoostClassifier'