# src/models/fusion/feature_level_fusion.py
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.models.core import IModel, IEncoder, IClassifier


class FeatureLevelFusion(IModel):
    """
    Feature-level fusion of any IEncoder encoders.

    Pipeline (fit):
        1. encoder.fit_transform(X, y, X_val, y_val)  for each encoder: its training features
        2. StandardScaler per block
        3. np.concatenate → classifier.fit()

    Pipeline (predict):
        1. encoder.extract_features(X)  for each encoder
        2. StandardScaler.transform()   per block
        3. np.concatenate → classifier.predict()

    Args:
        encoders:   List[IEncoder] — any mix of NNWrapper, IEncoder, etc.
        classifier: IClassifier — SVM, LDA, or any classical classifier.
    """

    def __init__(
        self,
        encoders:   List[IEncoder],
        classifier: IClassifier,
    ):
        super().__init__()
        self.encoders   = encoders
        self.classifier = classifier
        self._scalers:  List[StandardScaler] = []

    def _extract_all(self, X: np.ndarray) -> List[np.ndarray]:
        return [enc.extract_features(X) for enc in self.encoders]

    def _scale_and_concat(
        self,
        blocks: List[np.ndarray],
        fit:    bool = False,
    ) -> np.ndarray:
        scaled: List[np.ndarray] = []
        for i, block in enumerate(blocks):
            if fit:
                scaler = StandardScaler()
                scaled.append(scaler.fit_transform(block))
                self._scalers.append(scaler)
            else:
                scaled.append(self._scalers[i].transform(block))
        return np.concatenate(scaled, axis=1)

    def fit(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self.fit_transform(X, y, X_val=X_val, y_val=y_val)

    def fit_transform(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        """Fits the encoders and the classifier; returns the fused training features the classifier learned from."""
        self._scalers = []
        blocks = [enc.fit_transform(X, y, X_val=X_val, y_val=y_val) for enc in self.encoders]
        X_fused = self._scale_and_concat(blocks, fit=True)
        self.classifier.fit(X_fused, y)
        self.is_fitted = True
        return X_fused

    def fit_info(self) -> Dict[str, Any]:
        fit_info = getattr(self.classifier, 'fit_info', None)
        return fit_info() if fit_info is not None else {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('FeatureLevelFusion is not fitted yet, call fit() first.')
        return self.classifier.predict(
            self._scale_and_concat(self._extract_all(X), fit=False)
        )

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        Returns the full fused feature vector — scaled and concatenated.
        Allows FeatureLevelFusion to itself be used as an encoder in a
        deeper fusion pipeline.
        """
        if not self.is_fitted:
            raise RuntimeError('FeatureLevelFusion is not fitted yet, call fit() first.')
        return self._scale_and_concat(self._extract_all(X), fit=False)

    def clone(self) -> FeatureLevelFusion:
        return FeatureLevelFusion(
            encoders=[deepcopy(enc) for enc in self.encoders],
            classifier=deepcopy(self.classifier),
        )

    def get_hyperparams(self) -> dict:
        return {
            'encoders':   [enc.get_hyperparams() for enc in self.encoders],
            'classifier': self.classifier.get_hyperparams(),
        }
    
    def get_specs(self) -> Dict:
        if not self.encoders:
            raise RuntimeError('DecisionLevelFusion has no models - cannot get specs.')
        return self.encoders[0].get_specs()

    def save(self, path: str) -> None:
        raise NotImplementedError('FeatureLevelFusion.save() not yet implemented.')

    @classmethod
    def load(cls, path: str) -> FeatureLevelFusion:
        raise NotImplementedError('FeatureLevelFusion.load() not yet implemented.')

    @property
    def name(self) -> str:
        enc_names = '+'.join(enc.name for enc in self.encoders)
        return f'FeatureLevelFusion({enc_names})'