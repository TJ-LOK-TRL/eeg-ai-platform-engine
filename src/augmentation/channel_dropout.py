# src/augmentation/channel_dropout.py

from typing import Tuple

import numpy as np

from src.augmentation.base import BaseAugmentation


class ChannelDropoutAugmentation(BaseAugmentation):
    """
    Zeros random channels per trial and appends the masked copies.
    Doubles the training dataset.
    """

    def __init__(self, dropout_prob: float = 0.1, random_state: int = 42):
        self.dropout_prob = dropout_prob
        self.random_state = random_state
        self.rng          = np.random.default_rng(random_state)

    def transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_dropped = X.copy()
        for i in range(len(X)):
            mask = self.rng.random(X.shape[1]) < self.dropout_prob
            X_dropped[i, mask, :] = 0.0
        return (
            np.concatenate([X, X_dropped], axis=0),
            np.concatenate([y, y],         axis=0),
        )
