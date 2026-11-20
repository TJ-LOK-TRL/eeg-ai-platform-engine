# src/preprocessing/base_split_step.py

import inspect
import json
from abc import ABC, abstractmethod
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np

from src.data.data_specs import DataSpecs


class SplitGroups(NamedTuple):
    """Each trial's group (its subject and session) in the three splits; val is None without validation trials."""
    train: np.ndarray
    val:   Optional[np.ndarray]
    test:  np.ndarray


class SplitSpecs(NamedTuple):
    """The DataSpecs of the training, validation and test trials."""
    train: DataSpecs
    val:   DataSpecs
    test:  DataSpecs


class BaseSplitStep(ABC):
    """
    Abstract interface for steps that operate on the train/val/test split.

    Both preprocessing steps (BasePreprocessor) and augmentation steps
    (BaseAugmentation) implement this interface, making them composable
    inside SplitPipeline without isinstance checks.

    Any future category of per-subject step only needs to inherit from
    BaseSplitStep — the pipeline and YAML loader discover it automatically
    through the registry's category scan.

    __call__(X_train, y_train, X_val, y_val, X_test, y_test, groups=None) -> 6-tuple
        Required. Applied once per subject, after the train/val/test split
        (X_val/y_val are None when the evaluator's validation_ratio is 0).
        groups: each trial's subject and session (None when unknown), for
        steps that work per group; a step that adds, removes or reorders
        trials leaves them unmatched, so a step using them checks their lengths.
        May modify X_train, y_train, X_val, X_test; y_test is never modified.
        X_val must be treated like X_test (held-out, transform-only, never
        used to fit anything) — mixing it into X_train or fitting on it
        reintroduces exactly the leakage this split order exists to avoid.

    output_specs(specs) -> specs
        Optional (default: unchanged). Declares how this step changes
        DataSpecs (e.g. n_times after sliding-window cropping) so callers
        can size the model before any data is loaded: the input the
        network is built for.

    output_split_specs(specs) -> specs
        Optional (default: output_specs for each split). The specs of the
        training, validation and test trials after this step, when they
        differ from output_specs (e.g. trials kept whole while the network
        is built for a window cut from them during training and evaluation).

    fingerprint() -> str
        The step's identity for cache keys: its class and constructor
        parameters, read from the attributes of the same name (as sklearn
        does), so every step keeps each parameter it receives.
    """

    @abstractmethod
    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        ...

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        return specs

    def output_split_specs(self, specs: SplitSpecs) -> SplitSpecs:
        return SplitSpecs(*(self.output_specs(s) for s in specs))

    def get_params(self) -> Dict[str, Any]:
        """The constructor parameters, read from the attributes of the same name."""
        params = {}
        for name, param in inspect.signature(type(self).__init__).parameters.items():
            if name == 'self' or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            if not hasattr(self, name):
                raise AttributeError(f'{type(self).__name__} does not keep its parameter {name!r} as an attribute '
                                     f'of the same name, so it has no fingerprint.')
            params[name] = getattr(self, name)
        return params

    def fingerprint(self) -> str:
        params = {name: _identity(value) for name, value in self.get_params().items()}
        return json.dumps({'class': type(self).__name__, 'params': params}, sort_keys=True, default=str)


def _identity(value: Any) -> Any:
    """A parameter as it enters a fingerprint: steps (also inside lists) by their own fingerprint."""
    if isinstance(value, BaseSplitStep):
        return value.fingerprint()
    if isinstance(value, (list, tuple)):
        return [_identity(v) for v in value]
    return value
