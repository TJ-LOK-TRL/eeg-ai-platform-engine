# src/models/wrappers/encoder_classifier_wrapper.py
import joblib
from pathlib import Path
from typing import Any, Dict

from src.models.core.base_encoder_wrapper import BaseEncoderWrapper
from src.models.core.i_encoder import IEncoder
from src.models.core.i_model import IModel
from src.models.core.i_classifier import IClassifier
import numpy as np

class EncoderClassifierWrapper(BaseEncoderWrapper, IModel):
    """
    Generic wrapper - pairs any IEncoder with any IClassifier.
    Analogous to NNWrapper but for encoder + classical classifier pipelines.
    
    Usage:
        model = EncoderClassifierWrapper(
            encoder=FEMBAEncoder(specs, hparams),
            classifier=SVMClassifier(),
        )
    """
    def __init__(self, encoder: IEncoder, classifier: IClassifier):
        super().__init__(encoder=encoder)
        self.classifier = classifier

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self.fit_transform(X, y)

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        """Fits the encoder and the classifier; returns the training features the classifier learned from."""
        features = self.encoder.fit_transform(X, y)
        self.is_fitted = True
        self.classifier.fit(features, y)
        return features

    def fit_info(self) -> Dict[str, Any]:
        return self.classifier.fit_info()

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('Model not fitted yet.')
        features = self.extract_features(X)
        return self.classifier.predict(features)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('Model not fitted yet.')
        features = self.extract_features(X)
        return self.classifier.predict_proba(features)

    def clone(self) -> 'EncoderClassifierWrapper':
        return EncoderClassifierWrapper(
            encoder=self.encoder.clone(),
            classifier=self.classifier.clone(),
        )

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f'  Model saved to {path}')

    @classmethod
    def load(cls, path: str) -> 'EncoderClassifierWrapper':
        obj = joblib.load(path)
        print(f'  Model loaded from {path}')
        return obj

    @property
    def name(self) -> str:
        return f'{self.encoder.__class__.__name__}+{self.classifier.__class__.__name__}'

    def get_hyperparams(self) -> dict:
        return {
            'encoder': self.encoder.get_hyperparams(),
            'classifier': self.classifier.get_hyperparams(),
        }