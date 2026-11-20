# src/augmentation/time_shift.py

from typing import Tuple

import numpy as np

from src.augmentation.base import BaseAugmentation


class TimeShiftAugmentation(BaseAugmentation):
    """
    Randomly shifts each trial along the time axis and appends the shifted copies.
    Doubles the training dataset.
    """

    def __init__(self, max_shift: int = 50, random_state: int = 42):
        self.max_shift = max_shift
        self.random_state = random_state
        self.rng       = np.random.default_rng(random_state)

    def transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_shifted = np.zeros_like(X)
        for i in range(len(X)):
            shift = int(self.rng.integers(-self.max_shift, self.max_shift))
            X_shifted[i] = np.roll(X[i], shift, axis=-1)
        return (
            np.concatenate([X, X_shifted], axis=0),
            np.concatenate([y, y],         axis=0),
        )
