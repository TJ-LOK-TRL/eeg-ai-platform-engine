# src/models/core/base_encoder.py
from abc import ABC, abstractmethod
from typing import Optional, Type, TypeVar, final

import numpy as np

from src.data.data_specs import DataSpecs
from src.models.core.base_hparams import BaseHParams
from src.models.core.base_signal_model import BaseSignalModel
from src.models.core.i_encoder import IEncoder

T = TypeVar('T', bound='BaseEncoder')
H = TypeVar('H', bound=BaseHParams)


class BaseEncoder(BaseSignalModel[H], IEncoder, ABC):
    """
    Base for all feature extractors.
    Fuses IEncoder (contract + behaviour) with BaseSignalModel (specs + hparams).

    fit()/extract_features()/fit_transform() are fixed, final compositions of
    three smaller methods - subclasses implement those, never fit()/
    extract_features() directly, so there is one implementation of an
    encoder's logic, not two kept in sync by hand. fit_transform() computes
    trial_features() of the training trials once, for both the fit and their
    transform:
      - trial_features(X)                        → per-trial, split-independent
                                                      (must depend only on X, never on y or
                                                      on which other trials are present -
                                                      safe to cache and reuse across
                                                      different train/test splits of the same
                                                      data). Abstract - every encoder must
                                                      decide where its real computation goes.
      - fit_from_trial_features(features_train,y) → split-dependent fit. Default: no-op
                                                      (most encoders don't need one).
      - transform_from_trial_features(features)    → split-dependent transform. Default:
                                                      identity (most encoders don't need one).
      - fit_transform_from_trial_features(features_train,y) → split-dependent fit returning the
                                                      training trials' features. Default: the fit,
                                                      then the transform of the same trials.

    See papers/mypapers/benchmark/analysis/HANDOFF_feature_cache.md for why this split
    exists.

    Provides:
      - is_fitted                  → bool
      - fit() / extract_features() → final, see above
      - clone()                    → default via from_specs_and_hparams(), override if needed
      - save() / load()            → NotImplementedError by default, override if needed
      - get_hyperparams()          → via BaseSignalModel (hparams.to_dict())
      - get_specs()                → via BaseSignalModel (dataclasses.asdict(specs))
      - from_specs_and_hparams()   → via BaseSignalModel
      - name / __repr__
    """

    def __init__(self, specs: DataSpecs, hparams: H):
        super().__init__(specs=specs, hparams=hparams)
        # Encoders that never override fit_from_trial_features have nothing
        # split-dependent to fit - ready to extract features right away,
        # same as before this class composed fit()/extract_features().
        self.is_fitted: bool = type(self).fit_from_trial_features is BaseEncoder.fit_from_trial_features

    # ------------------------------------------------------------------
    # trial_features / fit_from_trial_features / transform_from_trial_features
    # ------------------------------------------------------------------

    @abstractmethod
    def trial_features(self, X: np.ndarray) -> np.ndarray: ...

    def fit_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> None:
        pass

    def transform_from_trial_features(self, features: np.ndarray) -> np.ndarray:
        return features

    @final
    def fit(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self.fit_from_trial_features(self.trial_features(X), y)
        self.is_fitted = True

    @final
    def fit_transform(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        features = self.fit_transform_from_trial_features(self.trial_features(X), y)
        self.is_fitted = True
        return features

    @final
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f'{self.__class__.__name__} must be fitted before extract_features().')
        return self.transform_from_trial_features(self.trial_features(X))

    # ------------------------------------------------------------------
    # Save / load - sensible defaults, override if needed
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        raise NotImplementedError(f'{self.__class__.__name__}.save() not implemented.')

    @classmethod
    def load(cls: Type[T], path: str) -> T:
        raise NotImplementedError(f'{cls.__name__}.load() not implemented.')

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(fitted={self.is_fitted})'