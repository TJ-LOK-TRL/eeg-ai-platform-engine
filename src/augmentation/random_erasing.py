# src/augmentation/random_erasing.py
from typing import ClassVar, Optional, Tuple

import numpy as np
import torch

from src.augmentation.base import BaseAugmentation
from src.preprocessing.base_split_step import SplitGroups


class RandomErasingAugmentation(BaseAugmentation):
    """
    Random erasing along time, as IFNet trains with it (after Zhong et al., 2020): each trial,
    with probability `probability` (IFNet's code erases when random() > p, i.e. with 1 - p; the
    same at its 0.5), gets one segment of int(f * n_times) samples, f uniform in
    [min_fraction, max_fraction], set to zero in every channel, starting at a sample uniform
    among those where the segment fits. Labels are unchanged.

    Training batches only (online, in an AugmentationCallback): as a split step it would erase
    the same segments for the whole run, removing data instead of varying it. The draws come
    from torch's global generator, so they follow the run's seed.
    """

    ONLINE_ONLY: ClassVar[bool] = True

    def __init__(self, probability: float = 0.5, min_fraction: float = 0.02, max_fraction: float = 1 / 3):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f'probability must be in [0, 1], got {probability}.')
        if not 0.0 <= min_fraction <= max_fraction <= 1.0:
            raise ValueError(f'need 0 <= min_fraction <= max_fraction <= 1, got {min_fraction} and {max_fraction}.')
        self.probability  = float(probability)
        self.min_fraction = float(min_fraction)
        self.max_fraction = float(max_fraction)

    def transform(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(X, torch.Tensor):
            raise TypeError(f'{self!r} erases training batches (torch tensors), got {type(X).__name__}.')
        n_trials, _, n_times = X.shape
        erased = torch.rand(n_trials) < self.probability
        widths = (torch.empty(n_trials).uniform_(self.min_fraction, self.max_fraction) * n_times).long()
        starts = (torch.rand(n_trials) * (n_times - widths + 1)).long()
        erased, widths, starts = (v.to(X.device, non_blocking=True) for v in (erased, widths, starts))
        t = torch.arange(n_times, device=X.device)
        mask = erased[:, None] & (t[None, :] >= starts[:, None]) & (t[None, :] < (starts + widths)[:, None])
        return X.masked_fill(mask[:, None, :], 0), y

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ):
        raise TypeError(f'{self!r} only erases training batches: put it in an AugmentationCallback, '
                        'not in the split steps.')

    def __repr__(self) -> str:
        return (f'RandomErasingAugmentation(probability={self.probability}, min_fraction={self.min_fraction}, '
                f'max_fraction={self.max_fraction})')
