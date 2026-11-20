# src/models/fusion/decision_level_fusion.py
from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional, Literal

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.models.core.i_model import IModel
from src.models.core.i_classifier import IClassifier

class DecisionLevelFusion(IModel):
    """
    Decision-level fusion of any IModel classifiers.

    Strategies:
        majority_voting  — most voted class wins (hard vote)
        soft_voting      — average of predict_proba, argmax wins
        weighted_voting  — weighted average of predict_proba
        stacking         — out-of-fold predictions train a meta-classifier,
                           final models are refit on full X_train

    Args:
        models:          List[IModel] — each must be a standalone classifier.
        strategy:        Combination strategy.
        weights:         Per-model weights for weighted_voting.
                         If None, uniform weights are used.
        meta_classifier: IClassifier for stacking strategy.
        n_splits:        Number of CV folds for stacking (default 5).
    """

    def __init__(
        self,
        models:          List[IModel],
        strategy:        Literal[
                             'majority_voting',
                             'soft_voting',
                             'weighted_voting',
                             'stacking',
                         ] = 'majority_voting',
        weights:         Optional[List[float]] = None,
        meta_classifier: Optional[IClassifier] = None,
        n_splits:        int = 5,
    ):
        super().__init__()
        self.models          = models
        self.strategy        = strategy
        self.weights         = weights
        self.meta_classifier = meta_classifier
        self.n_splits        = n_splits

        if weights is not None and len(weights) != len(models):
            raise ValueError(
                f'weights length ({len(weights)}) must match models length ({len(models)}).'
            )
        if strategy == 'weighted_voting' and weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        if strategy == 'stacking' and meta_classifier is None:
            raise ValueError('strategy="stacking" requires a meta_classifier.')

        self.classes_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _collect_predictions(self, X: np.ndarray) -> np.ndarray:
        """
        Collect hard predictions from all models.
        Shape: (n_models, n_samples)
        """
        return np.stack([m.predict(X) for m in self.models], axis=0)

    @staticmethod
    def _majority_vote(preds: np.ndarray) -> np.ndarray:
        """
        Per-sample majority vote across models' predictions. Works for any
        label dtype (str class names included) — scipy.stats.mode dropped
        support for non-numeric input in SciPy >=1.11. Ties are broken by
        sorted label order (np.unique output order), which is deterministic.
        """
        n_samples = preds.shape[1]
        out = np.empty(n_samples, dtype=preds.dtype)
        for j in range(n_samples):
            labels, counts = np.unique(preds[:, j], return_counts=True)
            out[j] = labels[np.argmax(counts)]
        return out

    def _collect_probas(self, X: np.ndarray) -> np.ndarray:
        """
        Collect predicted probabilities from all models.
        Shape: (n_models, n_samples, n_classes)
        """
        probas = []
        for m in self.models:
            probas.append(m.predict_proba(X))
        return np.stack(probas, axis=0)

    def _fit_stacking(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> None:
        """
        Trains the meta-classifier using out-of-fold predictions to avoid
        leakage, then refits all models on full X_train.

        Why OOF avoids leakage:
            Each fold model is trained on K-1 folds and predicts the held-out
            fold — it has never seen those samples. The meta-classifier is then
            trained on these honest predictions. After OOF, all models are
            refit on the full X_train so predict() uses models trained on
            all available data.
        """
        n_samples: int       = len(y)
        n_models:  int       = len(self.models)
        oof_preds: np.ndarray = np.empty((n_samples, n_models), dtype=object)

        kf = StratifiedKFold(n_splits=self.n_splits, shuffle=False)

        for train_idx, val_idx in kf.split(X, y):
            X_fold_train: np.ndarray = X[train_idx]
            X_fold_val:   np.ndarray = X[val_idx]
            y_fold_train: np.ndarray = y[train_idx]
            y_fold_val:   np.ndarray = y[val_idx]

            for i, model in enumerate(self.models):
                fold_model = model.clone()
                fold_model.fit(X_fold_train, y_fold_train, X_val=X_fold_val, y_val=y_fold_val)
                oof_preds[val_idx, i] = fold_model.predict(X_fold_val)

        # meta-classifier sees only out-of-fold predictions - no leakage
        self.meta_classifier.fit(oof_preds, y)

        # refit final models on full X_train for use in predict()
        for model in self.models:
            model.fit(X, y, X_val=X_val, y_val=y_val)

    # ------------------------------------------------------------------
    # IModel
    # ------------------------------------------------------------------

    def fit(
        self,
        X:     np.ndarray,
        y:     np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        self.classes_ = np.unique(y)

        if self.strategy == 'stacking':
            self._fit_stacking(X, y, X_val, y_val)
        else:
            for model in self.models:
                model.fit(X, y, X_val=X_val, y_val=y_val)

        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError('DecisionLevelFusion is not fitted yet, call fit() first.')

        if self.strategy == 'majority_voting':
            preds: np.ndarray = self._collect_predictions(X)
            return self._majority_vote(preds)

        if self.strategy == 'soft_voting':
            probas: np.ndarray = self._collect_probas(X)
            return self.classes_[np.argmax(probas.mean(axis=0), axis=1)]

        if self.strategy == 'weighted_voting':
            probas                = self._collect_probas(X)
            weights: np.ndarray  = np.array(self.weights)
            weighted: np.ndarray = (
                probas * weights[:, np.newaxis, np.newaxis]
            ).sum(axis=0)
            return self.classes_[np.argmax(weighted, axis=1)]

        if self.strategy == 'stacking':
            X_meta: np.ndarray = self._collect_predictions(X).T
            return self.meta_classifier.predict(X_meta)

        raise ValueError(f'Unknown strategy: "{self.strategy}".')

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        Returns stacked predictions — (n_samples, n_models).
        Allows DecisionLevelFusion to be used as encoder in FeatureLevelFusion.
        """
        if not self.is_fitted:
            raise RuntimeError('DecisionLevelFusion is not fitted yet, call fit() first.')
        return self._collect_predictions(X).T

    def clone(self) -> DecisionLevelFusion:
        return DecisionLevelFusion(
            models=[deepcopy(m) for m in self.models],
            strategy=self.strategy,
            weights=self.weights.copy() if self.weights is not None else None,
            meta_classifier=deepcopy(self.meta_classifier),
            n_splits=self.n_splits,
        )

    def get_hyperparams(self) -> dict:
        return {
            'models':   [m.get_hyperparams() for m in self.models],
            'strategy': self.strategy,
            'weights':  self.weights,
            'n_splits': self.n_splits,
        }
    
    def get_specs(self) -> Dict:
        if not self.models:
            raise RuntimeError('DecisionLevelFusion has no models - cannot get specs.')
        return self.models[0].get_specs()

    def save(self, path: str) -> None:
        raise NotImplementedError('DecisionLevelFusion.save() not yet implemented.')

    @classmethod
    def load(cls, path: str) -> DecisionLevelFusion:
        raise NotImplementedError('DecisionLevelFusion.load() not yet implemented.')

    @property
    def name(self) -> str:
        model_names = '+'.join(m.name for m in self.models)
        return f'DecisionLevelFusion({self.strategy}, {model_names})'