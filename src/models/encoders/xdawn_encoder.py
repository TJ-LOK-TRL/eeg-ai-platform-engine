# src/models/encoders/xdawn_encoder.py
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


@dataclass
class XdawnHParams(BaseHParams):
    nfilter: int = 4


class XdawnEncoder(BaseEncoder[XdawnHParams]):
    """
    xDAWN spatial filters (class-conditional evoked-response enhancement)
    + Covariance + Tangent Space feature extractor.
    Pair with EncoderClassifierWrapper.
    fit() requires y — xDAWN needs class labels to learn the spatial filters.

    Different mechanism from RiemannianEncoder (raw covariance, no spatial
    filtering) and from CSPEncoder (spatial filters that maximize variance
    ratio between classes): xDAWN filters maximize the SNR of the
    class-conditional evoked response before computing covariance.
    """

    def __init__(self, specs: DataSpecs, hparams: XdawnHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)
        self.nfilter = hparams.nfilter
        self._xdawn_ts: Optional[Tuple[XdawnCovariances, TangentSpace]] = None

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        # No split-independent precompute worth caching - XdawnCovariances
        # is itself class-conditional (uses y), so it's the (split-dependent)
        # supervised step, see below.
        return X

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        X_64 = features_train.astype(np.float64)
        xdawn = XdawnCovariances(nfilter=self.nfilter, estimator='oas', xdawn_estimator='oas')
        ts = TangentSpace()
        ts.fit(xdawn.fit_transform(X_64, y_train))
        self._xdawn_ts = (xdawn, ts)

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        xdawn, ts = self._xdawn_ts
        return ts.transform(xdawn.transform(features.astype(np.float64)))
