# src/augmentation/base.py

from abc import abstractmethod
from typing import Any, ClassVar, Dict, Optional, Tuple, Type

import numpy as np

from src.data.data_specs import DataSpecs
from src.preprocessing.base_split_step import BaseSplitStep, SplitGroups

_AUGMENTATIONS: Dict[str, Type['BaseAugmentation']] = {}


class BaseAugmentation(BaseSplitStep):
    """
    Abstract base for EEG data augmentation.

    Augmentation differs from preprocessing:
      Preprocessing  X → X'           same structure, different representation,
                                       applied equally to all data splits.
      Augmentation   (X, y) → (X', y') synthetic new samples, |X'| >= |X|,
                                       applied to training data only.

    Two interfaces:

    transform(X, y) -> (X, y)
        Core augmentation logic. Always called on training data only.
        Returns the augmented (X, y) pair — may be larger than the input.

    __call__(X_train, y_train, X_val, y_val, X_test, y_test, groups=None) -> 6-tuple
        Per-subject-preprocessor protocol.
        Default: augments train, passes val/test through unchanged.
        Override when val/test also need a transformation (e.g.
        SlidingWindowAugmentation crops X_val and X_test so train
        and val/test have the same n_times). X_val must be treated like
        X_test, never expanded/duplicated the way X_train is — doing so
        would put near-duplicate samples of the same source trial on both
        sides of the train/val boundary, exactly the leakage this split
        order exists to avoid.

    output_specs(specs) -> specs
        Declares how this augmentation changes DataSpecs.
        Default: unchanged (n_times, n_channels, n_classes all preserved).
        Override when n_times changes (e.g. SlidingWindowAugmentation).

    eval_view(X) -> X
        A batch of training trials as the evaluation would see them, for steps that need the
        training data in evaluation form (e.g. recalibrating BatchNorm). Default: unchanged.

    ONLINE_ONLY: True for an augmentation that only works on training batches (in an
    AugmentationCallback), never as a split step.

    to_dict() / from_dict(d): its class name and constructor parameters, and back.
    """

    ONLINE_ONLY: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _AUGMENTATIONS[cls.__name__] = cls

    def to_dict(self) -> Dict[str, Any]:
        return {'augmentation': type(self).__name__, **self.get_params()}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> 'BaseAugmentation':
        d = dict(d)
        return _AUGMENTATIONS[d.pop('augmentation')](**d)

    @abstractmethod
    def transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Augment training data. Input shape (n_trials, n_channels, n_times)."""
        ...

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        return specs

    def eval_view(self, X):
        """Training trials as the evaluation sees them (e.g. a crop's fixed window). Default: unchanged."""
        return X

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        X_train, y_train = self.transform(X_train, y_train)
        return X_train, y_train, X_val, y_val, X_test, y_test
