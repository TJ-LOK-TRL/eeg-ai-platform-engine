# src/augmentation/mixup.py
from typing import ClassVar, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.augmentation.base import BaseAugmentation
from src.preprocessing.base_split_step import SplitGroups


class MixupAugmentation(BaseAugmentation):
    """
    Mixup (Zhang et al., 2018), as EEG-SimpleConv trains with it: one lam per batch, drawn from
    Beta(alpha, alpha) (alpha=1: uniform in [0, 1], the EEG-SimpleConv setting), and a random
    pairing of the batch's trials (a permutation, so a pair may be of another class). Each trial
    becomes lam * trial + (1 - lam) * its pair, and its label the same mix of the two labels as
    class distributions over n_classes (the number of model outputs). Cross-entropy on that
    distribution equals lam * CE(label) + (1 - lam) * CE(pair's label), up to rounding.

    Training batches only (online, in an AugmentationCallback): its labels are distributions,
    which no split of the data could carry. Labels that arrive as distributions (from an earlier
    mixing step) are mixed as they are. lam and the pairing come from torch's global generator.
    """

    ONLINE_ONLY: ClassVar[bool] = True

    def __init__(self, n_classes: int, alpha: float = 1.0):
        if n_classes < 2:
            raise ValueError(f'n_classes must be at least 2, got {n_classes}.')
        if alpha <= 0:
            raise ValueError(f'alpha must be positive, got {alpha}.')
        self.n_classes = n_classes
        self.alpha = float(alpha)

    def transform(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(X, torch.Tensor):
            raise TypeError(f'{self!r} mixes training batches (torch tensors), got {type(X).__name__}.')
        lam = float(torch.distributions.Beta(self.alpha, self.alpha).sample())
        perm = torch.randperm(len(X)).to(X.device, non_blocking=True)
        targets = F.one_hot(y, self.n_classes).to(X.dtype) if y.dim() == 1 else y
        return lam * X + (1 - lam) * X[perm], lam * targets + (1 - lam) * targets[perm]

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ):
        raise TypeError(f'{self!r} only mixes training batches: put it in an AugmentationCallback, '
                        'not in the split steps.')

    def __repr__(self) -> str:
        return f'MixupAugmentation(n_classes={self.n_classes}, alpha={self.alpha})'
