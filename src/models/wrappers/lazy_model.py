# src/models/wrappers/lazy_model.py
"""
LazyModel — defers model instantiation until DataSpecs are available.

Used by the benchmark runner for NN architectures whose input dimensions
(n_channels, n_times, n_classes) are only known after loading the dataset.

The factory callable captures hparams and trainer config in a closure,
so the caller only needs to provide DataSpecs at instantiation time.

Usage (typically built by BenchmarkRunner):
    model = LazyModel(
        model_name='EEGNet',
        factory=lambda specs: NNWrapper(EEGNetModel(specs, hparams), SingleRun(trainer_cfg)),
    )
    # later, when dataset is loaded:
    model.instantiate(specs)
    result = evaluator.run()
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

import numpy as np

from src.data.data_specs import DataSpecs
from src.models.core.i_model import IModel
from src.preprocessing.base_split_step import BaseSplitStep

T_MD = TypeVar('T_MD', bound=IModel)


class LazyModel(IModel, Generic[T_MD]):
    """
    Lazy initialization wrapper — defers construction until specs are known.

    Parameters
    ----------
    model_name : str
        Display name used in reports and cache keys.
    factory : Callable[[DataSpecs], T_MD]
        Called once with DataSpecs to produce the concrete model instance.
        Should capture hparams and trainer config in a closure.
    """

    def __init__(
        self,
        model_name: str,
        factory:    Callable[[DataSpecs], T_MD],
    ) -> None:
        self.model_name = model_name
        self._factory   = factory
        self._inner:    Optional[T_MD] = None

    # ── instantiation ─────────────────────────────────────────────────────────

    def instantiate(self, specs: DataSpecs) -> None:
        """
        Build the concrete model using the provided DataSpecs.
        Must be called before fit(), predict(), or extract_features().
        Called automatically by BenchmarkRunner._inject_specs().
        """
        self._inner = self._factory(specs)

    @property
    def inner(self) -> T_MD:
        if self._inner is None:
            raise RuntimeError(
                f'LazyModel "{self.model_name}": instantiate(specs) has not been called. '
                f'Ensure BenchmarkRunner injects specs before evaluation.'
            )
        return self._inner

    # ── IModel interface ─────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self.model_name

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self.inner.fit(X, y, **kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.inner.predict(X)

    def fit_info(self) -> Dict[str, Any]:
        return self.inner.fit_info()

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        return self.inner.extract_features(X)

    def clone(self) -> LazyModel:
        """
        Clone by creating a new LazyModel with the same factory.
        If already instantiated, the clone is also instantiated with the same specs.
        """
        cloned = LazyModel(model_name=self.model_name, factory=self._factory)
        if self._inner is not None:
            cloned.instantiate(DataSpecs(**self.inner.get_specs()))
        return cloned

    def save(self, path: str) -> None:
        self.inner.save(path)

    @classmethod
    def load(cls, path: str) -> LazyModel:
        raise NotImplementedError(
            'LazyModel.load() is not supported — load the inner model directly '
            'via NNWrapper.load() or the appropriate concrete class.'
        )

    def get_hyperparams(self) -> Dict:
        return self.inner.get_hyperparams()

    def get_specs(self) -> Dict:
        return self.inner.get_specs()

    def fingerprint(self) -> str:
        """
        Fingerprint delegates to the inner model once instantiated.
        Before instantiation returns a placeholder — cache keys built before
        instantiation will not match those built after. Always instantiate
        before calling make_key().
        """
        if self._inner is None:
            return json.dumps({'lazy': self.model_name}, sort_keys=True)
        return self.inner.fingerprint()

    def __repr__(self) -> str:
        status = 'instantiated' if self._inner is not None else 'pending'
        return f'LazyModel({self.model_name}, {status})'