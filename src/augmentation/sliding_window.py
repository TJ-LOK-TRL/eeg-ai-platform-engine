# src/augmentation/sliding_window.py

import dataclasses
from typing import Optional, Tuple

import numpy as np

from src.augmentation.base import BaseAugmentation
from src.preprocessing.base_split_step import SplitGroups
from src.data.data_specs import DataSpecs


class SlidingWindowAugmentation(BaseAugmentation):
    """
    Cropped training via overlapping windows (Schirrmeister et al. 2017).

    Training:  each trial is sliced into overlapping windows of `window_size`
               samples, each window inherits the trial's label.
               Multiplies the dataset by approximately n_times // window_stride.

    Val/test:  X_val and X_test are cropped to `window_size` samples, from
               `eval_start` (a sample index), or centred when it is None
               (never windowed/duplicated like X_train) so that train and
               val/test have identical n_times (required by fixed-architecture
               models such as DeepConvNet). X_val is treated exactly like
               X_test — it must stay a single crop per trial, both because it
               needs to proxy real test-time behaviour and because expanding
               it into overlapping windows the way X_train is expanded would
               reintroduce leakage if X_val and X_train windows ever shared a
               source trial.

    output_specs() declares n_times=window_size so callers can size the model
    before any data is loaded.

    Trials shorter than `window_size` (e.g. PhysionetMI, 481 samples, with
    window_size=500) cannot be windowed: the augmentation is then a no-op
    (train/val/test and specs pass through unchanged) and the model sees the
    full trials, as the canonical benchmark did for PhysionetMI.
    """

    def __init__(
        self,
        window_size:   int,
        window_stride: int           = 32,
        random_state:  int           = 42,
        eval_start:    Optional[int] = None,
    ):
        if eval_start is not None and eval_start < 0:
            raise ValueError(f'eval_start must be >= 0, got {eval_start}.')
        self.window_size   = window_size
        self.window_stride = window_stride
        self.eval_start    = eval_start
        self.random_state  = random_state
        self.rng           = np.random.default_rng(random_state)

    def _applies(self, n_times: int) -> bool:
        return n_times >= self.window_size

    def transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_times    = X.shape[2]
        if not self._applies(n_times):
            return X, y
        windows_X: list = []
        windows_y: list = []
        for i in range(len(X)):
            start = 0
            while start + self.window_size <= n_times:
                windows_X.append(X[i, :, start : start + self.window_size])
                windows_y.append(y[i])
                start += self.window_stride
        return (
            np.array(windows_X, dtype=X.dtype),
            np.array(windows_y, dtype=y.dtype),
        )

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        if not self._applies(specs.n_times):
            return specs
        if self.eval_start is not None and self.eval_start + self.window_size > specs.n_times:
            raise ValueError(f'eval_start {self.eval_start} + window_size {self.window_size} exceeds the {specs.n_times} samples of a trial.')
        return dataclasses.replace(specs, n_times=self.window_size)

    def _eval_crop(self, X: np.ndarray) -> np.ndarray:
        n_times = X.shape[2]
        if not self._applies(n_times):
            return X
        start = (n_times - self.window_size) // 2 if self.eval_start is None else self.eval_start
        if start + self.window_size > n_times:
            raise ValueError(f'eval_start {start} + window_size {self.window_size} exceeds the {n_times} samples of a trial.')
        return X[:, :, start : start + self.window_size]

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        X_train, y_train = self.transform(X_train, y_train)
        X_val  = self._eval_crop(X_val) if X_val is not None else None
        X_test = self._eval_crop(X_test)
        return X_train, y_train, X_val, y_val, X_test, y_test
