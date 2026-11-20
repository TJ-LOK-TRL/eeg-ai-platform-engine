# src/models/selectors/kbest_selector.py
import hashlib
from collections import OrderedDict
from typing import Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np
from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from src.models.selectors.base_selector import BaseSelector

ScoreFuncName = Literal['f_classif', 'mutual_info_classif', 'chi2', 'single_feature_svm']

_SCORE_FUNCS: Dict[str, Callable[..., np.ndarray]] = {
    'f_classif':           f_classif,
    'mutual_info_classif': mutual_info_classif,
    'chi2':                chi2,
}

SVM_SCORE_SPLITS = 5

# single_feature_svm scores by (X, y, random_state): every k of a grid search fits the
# selector again on the same training data, and the scores do not depend on k.
_SVM_SCORE_CACHE: 'OrderedDict[Tuple[str, int], np.ndarray]' = OrderedDict()
_SVM_SCORE_CACHE_SIZE = 64


def _data_key(X: np.ndarray, y: np.ndarray) -> str:
    digest = hashlib.sha256(str((X.shape, X.dtype.str, y.shape, y.dtype.str)).encode())
    for array in (X, y):
        array = np.ascontiguousarray(array)
        if array.size:
            digest.update(memoryview(array).cast('B') if array.dtype != object else repr(array.tolist()).encode())
    return digest.hexdigest()


def single_feature_svm_scores(X: np.ndarray, y: np.ndarray, random_state: Optional[int] = 42) -> np.ndarray:
    """
    Score of every feature on its own: mean accuracy of an RBF SVM (C=1, gamma='scale')
    over a shuffled stratified 5-fold CV of that single column. Cached unless random_state is None.
    """
    key = (_data_key(X, y), random_state)
    cached = _SVM_SCORE_CACHE.get(key) if random_state is not None else None
    if cached is not None:
        _SVM_SCORE_CACHE[key] = _SVM_SCORE_CACHE.pop(key, cached)     # most recently used
        return cached.copy()
    cv = StratifiedKFold(n_splits=SVM_SCORE_SPLITS, shuffle=True, random_state=random_state)
    scores = np.array([
        cross_val_score(SVC(kernel='rbf', C=1.0, gamma='scale'), X[:, j:j + 1], y, cv=cv, n_jobs=1).mean()
        for j in range(X.shape[1])
    ])
    if random_state is not None:
        _SVM_SCORE_CACHE[key] = scores.copy()
        while len(_SVM_SCORE_CACHE) > _SVM_SCORE_CACHE_SIZE:
            _SVM_SCORE_CACHE.popitem(last=False)
    return scores


class KBestSelector(BaseSelector):
    """
    Keeps the k features with the highest univariate score, the score chosen by name
    so it can be written in YAML. k larger than the number of features keeps them all.
    Safe inside Pipeline and GridSearchCV: fit only sees X_train.

    score_func:
        f_classif, mutual_info_classif, chi2 : sklearn's SelectKBest with that score
                                               (chi2 needs non-negative features)
        single_feature_svm : single_feature_svm_scores; features are ranked with
                             np.argsort(scores)[::-1] and kept in that order, which
                             get_support(indices=True) returns too (a mask has no order)
    random_state : seed of the single_feature_svm folds (unused by the other scores)
    """

    def __init__(
        self,
        k:            Union[int, Literal['all']] = 10,
        score_func:   ScoreFuncName              = 'f_classif',
        random_state: int                        = 42,
    ):
        self.k            = k
        self.score_func   = score_func
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'KBestSelector':
        if self.k != 'all' and (isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)) or self.k < 0):
            raise ValueError(f"k must be a non-negative int or 'all', got {self.k!r}.")
        if self.score_func == 'single_feature_svm':
            scores    = single_feature_svm_scores(X, y, self.random_state)
            ranking   = np.argsort(scores)[::-1]
            self._idx = ranking if self.k == 'all' else ranking[:self.k]
            self._n_features = X.shape[1]
            return self
        if self.score_func not in _SCORE_FUNCS:
            raise ValueError(f'Unknown score_func {self.score_func!r}. Available: {[*_SCORE_FUNCS, "single_feature_svm"]}')
        self._idx = None
        self._selector = SelectKBest(score_func=_SCORE_FUNCS[self.score_func], k=self.k).fit(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if getattr(self, '_idx', None) is not None:
            return X[:, self._idx]
        return self._selector.transform(X)

    def get_support(self, indices: bool = False) -> np.ndarray:
        if getattr(self, '_idx', None) is None:
            return self._selector.get_support(indices=indices)
        if indices:
            return self._idx.copy()
        mask = np.zeros(self._n_features, dtype=bool)
        mask[self._idx] = True
        return mask
