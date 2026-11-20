# src/augmentation/gaussian_noise.py

from typing import Tuple

import numpy as np

from src.augmentation.base import BaseAugmentation


class GaussianNoiseAugmentation(BaseAugmentation):
    """
    Adds Gaussian noise to each trial and appends the noisy copies.
    Doubles the training dataset.
    """

    def __init__(self, noise_std: float = 0.1, random_state: int = 42):
        self.noise_std = noise_std
        self.random_state = random_state
        self.rng       = np.random.default_rng(random_state)

    def transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        noise = self.rng.normal(0, self.noise_std, X.shape).astype(X.dtype)
        return (
            np.concatenate([X, X + noise], axis=0),
            np.concatenate([y, y],         axis=0),
        )
