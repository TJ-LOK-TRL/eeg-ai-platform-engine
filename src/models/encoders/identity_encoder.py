# src/models/encoders/identity_encoder.py
import numpy as np
from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_encoder import BaseEncoder


class IdentityEncoder(BaseEncoder[BaseHParams]):
    """Passes data through unchanged — flattens to 2D for classifiers."""

    def __init__(self, specs: DataSpecs, hparams: BaseHParams) -> None:
        super().__init__(specs=specs, hparams=hparams)

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        return X.reshape(len(X), -1)