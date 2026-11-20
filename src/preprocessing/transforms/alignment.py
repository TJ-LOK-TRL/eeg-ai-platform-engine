# src/preprocessing/transforms/alignment.py

from typing import Dict, Literal, Optional, Tuple

import numpy as np

from src.preprocessing.base_preprocessor import BasePreprocessor
from src.preprocessing.base_split_step import SplitGroups

# eigen-directions of the reference with less variance than this fraction of the largest (e.g. lost
# to a common average reference) carry no signal and are left at zero, as in a pseudo-inverse
_RELATIVE_FLOOR = 1e-10
# trials per float64 chunk when summing covariances, so no float64 copy of all the trials is made
_CHUNK = 256


class EuclideanAlignment(BasePreprocessor):
    """
    Euclidean alignment (He & Wu, 2020): the trials of a group (a subject in a session) are
    multiplied by R^-1/2, R the mean of their spatial covariances X X^T / n_times, so the group's
    mean covariance becomes the identity. No labels are used.

    As a split step, per group of the split steps' groups (one group per split without them):
      training:   each group by the R of its own trials;
      validation: by the R of its group's training trials;
      test:       test_reference='train': by the R of its group's training trials, or of all the
                  training trials for a group the training lacks (a new session or subject);
                  nothing of the test trials is used.
                  test_reference='test': by the R of its group's own test trials (unlabelled,
                  transductive), as He & Wu and EEG-SimpleConv align a new session or subject.
                  This is what aligns a subject the training lacks (cross-subject); a group of
                  very few trials gets a poor reference.
    The groups must still match the trials: it goes before any step that adds, removes or
    reorders trials. With 'test', the test trials must be as long as the training trials, so
    both references cover the same span.

    fit/transform (a recording or trials step): one R from all the trials it is fitted on.
    """

    def __init__(self, test_reference: Literal['train', 'test'] = 'train'):
        if test_reference not in ('train', 'test'):
            raise ValueError(f"test_reference must be 'train' or 'test', got {test_reference!r}.")
        self.test_reference = test_reference
        self._reference: Optional[np.ndarray] = None

    @staticmethod
    def _covariance_sum(X: np.ndarray) -> np.ndarray:
        """The sum over the trials X (n_trials, n_channels, n_times) of X X^T, in float64."""
        total = np.zeros((X.shape[1], X.shape[1]))
        for start in range(0, len(X), _CHUNK):
            x = X[start:start + _CHUNK].astype(np.float64)
            total += np.einsum('nct,ndt->cd', x, x, optimize=True)
        return total

    @staticmethod
    def _inverse_sqrt(R: np.ndarray) -> np.ndarray:
        w, v = np.linalg.eigh(R)
        keep = w > _RELATIVE_FLOOR * w.max()
        return (v * np.where(keep, 1.0 / np.sqrt(np.where(keep, w, 1.0)), 0.0)) @ v.T

    @classmethod
    def _reference_of(cls, X: np.ndarray) -> np.ndarray:
        """R^-1/2 of the mean spatial covariance X X^T / n_times of the trials X."""
        return cls._inverse_sqrt(cls._covariance_sum(X) / (X.shape[0] * X.shape[2]))

    @staticmethod
    def _apply(A: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.matmul(A.astype(X.dtype), X)

    def fit(self, X: np.ndarray) -> 'EuclideanAlignment':
        self._reference = self._reference_of(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._reference is None:
            raise RuntimeError('EuclideanAlignment is not fitted yet, call fit() first.')
        return self._apply(self._reference, X)

    def _by_group(self, X: np.ndarray, groups: np.ndarray, references: Dict[str, np.ndarray],
                  fallback: Optional[np.ndarray]) -> np.ndarray:
        out = np.empty_like(X)
        for group in np.unique(groups):
            idx = groups == group
            A = references.get(group, fallback)
            out[idx] = self._apply(A if A is not None else self._reference_of(X[idx]), X[idx])
        return out

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        if groups is None:
            groups = SplitGroups(np.zeros(len(X_train)), None if X_val is None else np.zeros(len(X_val)),
                                 np.zeros(len(X_test)))
        for name, X, g in (('training', X_train, groups.train), ('validation', X_val, groups.val),
                           ('test', X_test, groups.test)):
            if X is not None and (g is None or len(g) != len(X)):
                raise ValueError(f'{self!r}: {0 if g is None else len(g)} groups for {len(X)} {name} trials; it goes '
                                 'before the split steps that add or remove trials.')
        if self.test_reference == 'test' and X_test.shape[2] != X_train.shape[2]:
            raise ValueError(f'{self!r}: the test trials ({X_test.shape[2]} samples) are not as long as the training '
                             f'trials ({X_train.shape[2]}), so their references would cover different spans.')
        sums = {g: self._covariance_sum(X_train[groups.train == g]) for g in np.unique(groups.train)}
        n_times = X_train.shape[2]
        references = {g: self._inverse_sqrt(sums[g] / (np.sum(groups.train == g) * n_times)) for g in sums}
        pooled = self._inverse_sqrt(sum(sums.values()) / (len(X_train) * n_times))
        X_train = self._by_group(X_train, groups.train, references, None)
        X_val = self._by_group(X_val, groups.val, references, pooled) if X_val is not None else None
        X_test = (self._by_group(X_test, groups.test, {}, None) if self.test_reference == 'test'
                  else self._by_group(X_test, groups.test, references, pooled))
        return X_train, y_train, X_val, y_val, X_test, y_test

    def __repr__(self) -> str:
        return f'EuclideanAlignment(test_reference={self.test_reference!r})'
