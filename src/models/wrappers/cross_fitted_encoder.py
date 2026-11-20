# src/models/wrappers/cross_fitted_encoder.py
from typing import Dict

import numpy as np

from src.models.core.base_encoder_wrapper import BaseEncoderWrapper
from src.models.core.i_encoder import IEncoder
from src.models.search_splits.search_split import SearchSplit


class CrossFittedEncoder(BaseEncoderWrapper):
    """
    Out-of-fold training features for an encoder fitted with the labels.

    A training trial that helped fit a supervised encoder (e.g. one whose
    class references are built from the training trials) looks more like its
    class than any new trial can. Here every training trial's features come
    from a copy of the encoder fitted on the other folds only, so none is
    measured against what it helped build. The encoder that transforms new
    trials is fitted on all the training trials.

    Only the training features the next step learns from change
    (fit_transform); fit() followed by extract_features() gives the in-sample
    ones. trial_features() is computed once; only the split-dependent fit is
    repeated, once per fold and once on all the trials.

    folds: a splitter over the training trials whose held-out folds hold out
    every trial exactly once (a k-fold); a single holdout is rejected at fit.
    """

    def __init__(self, encoder: IEncoder, folds: SearchSplit):
        super().__init__(encoder=encoder)
        self.folds = folds

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        return self.fit_transform_from_trial_features(self.trial_features(X), y)

    def fit_transform_from_trial_features(self, features_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        n = len(y_train)
        features, times_held_out = None, np.zeros(n, dtype=int)
        for others, held_out in self.folds.split(np.zeros((n, 1)), y_train):
            fold = self.encoder.clone()
            fold.fit_from_trial_features(features_train[others], y_train[others])
            part = fold.transform_from_trial_features(features_train[held_out])
            if features is None:
                features = np.empty((n, *part.shape[1:]), dtype=part.dtype)
            features[held_out] = part
            times_held_out[held_out] += 1
        if not (times_held_out == 1).all():
            raise ValueError(f'CrossFittedEncoder: folds {self.folds!r} must hold out every training trial '
                             f'exactly once, but {int((times_held_out != 1).sum())} of {n} are not.')
        self.encoder.fit_from_trial_features(features_train, y_train)
        self.is_fitted = True
        return features

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        # the encoder may have been fitted through the trial features only, so new trials take the same path
        if not self.is_fitted:
            raise RuntimeError('CrossFittedEncoder is not fitted yet, call fit() or fit_transform() first.')
        return self.transform_from_trial_features(self.trial_features(X))

    def get_hyperparams(self) -> Dict:
        return {'encoder': self.encoder.get_hyperparams(), 'folds': repr(self.folds)}

    def clone(self) -> 'CrossFittedEncoder':
        return CrossFittedEncoder(encoder=self.encoder.clone(), folds=self.folds)

    @property
    def name(self) -> str:
        return f'CrossFitted({self.encoder.name})'
