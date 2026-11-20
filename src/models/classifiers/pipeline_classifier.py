# src/models/classifiers/pipeline_classifier.py
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from joblib import Memory
from sklearn.base import BaseEstimator, clone as sklearn_clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.models.core.i_classifier import IClassifier
from src.models.feature_steps.base_feature_step import BaseFeatureStep
from src.models.feature_steps.standard_scaling import StandardScaling
from src.models.search_splits.search_split import SearchSplit, StratifiedFolds

CLASSIFIER_STEP = 'clf'


def _stable(params: Dict[str, Any]) -> Dict[str, Any]:
    """params with functions and classes named by module.qualname, so the identity is the same in every process."""
    return {key: f'{value.__module__}.{value.__qualname__}' if callable(value) and hasattr(value, '__qualname__') else value
            for key, value in params.items()}


class PipelineClassifier(IClassifier):
    """
    Feature steps, then a classifier, with an optional grid search, as one IClassifier.

    steps      : feature steps applied in order before the classifier, each fitted on
                 the training data only (scaling, selectors, ...). Any sklearn transformer
                 works too. Default: standardisation only.
    param_grid : {'<step>__<param>': [values]}; the classifier's step is 'clf' and every
                 other step is named by step_names(). A grid search runs only when some
                 parameter has more than one value; otherwise the single values are set
                 and the pipeline is fitted once.
    cv         : how the grid search scores each candidate inside the training data.
    refit      : after a search, fit the chosen candidate again on all the training data
                 (True), or keep it as it was fitted on the training part of the search
                 split (False: needs a cv with a single split, e.g. StratifiedHoldout).
    cache_dir  : joblib cache for the fitted steps, so candidates that differ only in
                 the classifier's parameters do not refit the steps.

    After fit(), fit_info() gives the chosen parameters and their inner score.

    Usage:
        PipelineClassifier(
            classifier=SVMClassifier(),
            steps=[StandardScaling(), KBestSelector(score_func='single_feature_svm')],
            param_grid={'kbestselector__k': [5, 50, 1200], 'clf__C': [0.1, 1, 10]},
            cv=StratifiedHoldout(test_size=0.25),
        )
    """

    def __init__(
        self,
        classifier: IClassifier,
        steps:      Sequence[BaseFeatureStep]       = (StandardScaling(),),
        param_grid: Optional[Dict[str, List[Any]]]  = None,
        cv:         SearchSplit                     = StratifiedFolds(n_splits=5),
        n_jobs:     int                             = -1,
        cache_dir:  Optional[str]                   = None,
        refit:      bool                            = True,
    ):
        self.classifier = classifier
        self.steps      = steps
        self.param_grid = param_grid
        self.cv         = cv
        self.n_jobs     = n_jobs
        self.cache_dir  = cache_dir
        self.refit      = refit
        if not refit and cv.get_n_splits() != 1:
            raise ValueError(f'refit=False keeps the candidate fitted on the training part of the search split, '
                             f'so cv must have a single split, got {cv!r}.')
        self._check_param_grid()
        self._label_encoder = LabelEncoder()
        self._pipeline: Optional[BaseEstimator] = None
        self._fit_info: Dict[str, Any] = {}

    @staticmethod
    def step_names(steps: Sequence[Any]) -> List[str]:
        """Pipeline names of the feature steps (instances or classes): the lowercase class name, '-2', '-3', ... for repeats."""
        names: List[str] = []
        for step in steps:
            base = (step if isinstance(step, type) else type(step)).__name__.lower()
            name, n = base, 1
            while name in names or name == CLASSIFIER_STEP:
                n += 1
                name = f'{base}-{n}'
            names.append(name)
        return names

    def _named_steps(self) -> List[tuple]:
        steps = [sklearn_clone(step) for step in self.steps]
        return list(zip(self.step_names(steps), steps)) + [(CLASSIFIER_STEP, sklearn_clone(self.classifier))]

    def _check_param_grid(self) -> None:
        if not self.param_grid:
            return
        if not isinstance(self.param_grid, dict):
            raise ValueError(f'param_grid must be a dict {{"<step>__<param>": [values]}}, got {type(self.param_grid).__name__}.')
        params = Pipeline(self._named_steps()).get_params()
        for key, values in self.param_grid.items():
            if key not in params:
                raise ValueError(f'param_grid key {key!r} is not a parameter of this pipeline. '
                                 f'Steps: {self.step_names(self.steps) + [CLASSIFIER_STEP]}.')
            if isinstance(values, (str, bytes, dict)) or not hasattr(values, '__len__') or len(values) == 0:
                raise ValueError(f'param_grid[{key!r}] must be a non-empty sequence of values, got {values!r}.')

    def _searches(self) -> bool:
        return bool(self.param_grid) and any(len(values) > 1 for values in self.param_grid.values())

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        y_enc  = self._label_encoder.fit_transform(y)
        memory = Memory(location=self.cache_dir, verbose=0) if self.cache_dir else None
        pipe   = Pipeline(self._named_steps(), memory=memory)
        self._fit_info = {}
        if self._searches():
            search = GridSearchCV(pipe, self.param_grid, cv=self.cv, n_jobs=self.n_jobs, verbose=0, refit=self.refit)
            search.fit(X, y_enc)
            self._fit_info = {'chosen': dict(search.best_params_), 'inner_score': float(search.best_score_)}
            print(f'    [{self.name}] best: {search.best_params_}')
            if self.refit:
                self._pipeline = search
            else:
                train_idx, _ = next(self.cv.split(X, y_enc))
                self._pipeline = pipe.set_params(**search.best_params_).fit(X[train_idx], y_enc[train_idx])
        else:
            if self.param_grid:
                pipe.set_params(**{key: list(values)[0] for key, values in self.param_grid.items()})
            self._pipeline = pipe.fit(X, y_enc)

    def fit_info(self) -> Dict[str, Any]:
        """What the last fit chose: {'chosen': {param: value}, 'inner_score': float}, or {} without a search."""
        return dict(self._fit_info)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds: np.ndarray = self._pipeline.predict(X)
        return self._label_encoder.inverse_transform(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._pipeline.predict_proba(X)

    def to_sklearn(self) -> BaseEstimator:
        raise NotImplementedError(
            'PipelineClassifier cannot be nested inside another PipelineClassifier.'
        )

    def clone(self) -> 'PipelineClassifier':
        return PipelineClassifier(
            classifier=self.classifier.clone(),
            steps=[sklearn_clone(step) for step in self.steps],
            param_grid=self.param_grid,
            cv=self.cv,
            n_jobs=self.n_jobs,
            cache_dir=self.cache_dir,
            refit=self.refit,
        )

    def get_hyperparams(self) -> dict:
        return {
            'classifier': {'class': type(self.classifier).__name__, 'params': self.classifier.get_hyperparams()},
            'steps':      [{'class': type(step).__name__, 'params': _stable(step.get_params())} for step in self.steps],
            'param_grid': self.param_grid,
            'cv':         repr(self.cv),
            'refit':      self.refit,
        }

    @property
    def name(self) -> str:
        steps = ''.join(f'+{type(step).__name__}' for step in self.steps)
        grid  = '+grid' if self._searches() else ''
        return f'Pipeline({self.classifier.name}{steps}{grid})'
