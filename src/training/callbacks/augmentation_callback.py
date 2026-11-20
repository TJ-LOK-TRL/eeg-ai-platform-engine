# src/training/callbacks/augmentation_callback.py
from typing import Any, ClassVar, Dict, List, Tuple, Union

import numpy as np
import torch

from src.augmentation.base import BaseAugmentation
from src.training.callbacks.callbacks import Callback
from src.training.callbacks.registry import register_callback


@register_callback
class AugmentationCallback(Callback):
    """
    Online augmentation: applies each augmentation's transform(X, y), in order, to every
    training batch, so every epoch sees new versions of the trials. The transforms must keep
    the number of trials and work on torch tensors.

    repeats=m: the training batch becomes m copies of it, each through the augmentations with
    its own random draws, joined in order (copy 1's trials, then copy 2's, ...): repeated trial
    augmentation (IFNet), batch augmentation in Hoffer et al. (2019). One optimizer step sees m
    versions of each trial, in a batch m times larger. Needs random augmentations; with none
    the copies would be identical.

    augmentations: the augmentations, or their to_dict() (e.g. from a saved config).
    """

    name: ClassVar[str] = 'augmentation'

    def __init__(self, augmentations: List[Union[BaseAugmentation, Dict[str, Any]]], repeats: int = 1) -> None:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f'repeats must be an integer >= 1, got {repeats!r}.')
        if repeats > 1 and not augmentations:
            raise ValueError(f'repeats={repeats} without augmentations would only copy the batch.')
        self.augmentations = [a if isinstance(a, BaseAugmentation) else BaseAugmentation.from_dict(a)
                              for a in augmentations]
        self.repeats = repeats

    def on_batch_start(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.repeats == 1:
            return self._augment(X, y)
        if not isinstance(X, torch.Tensor):
            raise TypeError(f'repeats={self.repeats} joins copies of torch tensors, got {type(X).__name__}.')
        copies = [self._augment(X, y) for _ in range(self.repeats)]
        return torch.cat([X_copy for X_copy, _ in copies]), torch.cat([y_copy for _, y_copy in copies])

    def _augment(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for augmentation in self.augmentations:
            n_trials = len(X)
            X, y = augmentation.transform(X, y)
            if len(X) != n_trials:
                raise ValueError(f'{augmentation!r} changed the batch size ({n_trials} -> {len(X)}); '
                                 f'an online augmentation must keep the number of trials.')
        return X, y

    def eval_view(self, X: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        for augmentation in self.augmentations:
            X = augmentation.eval_view(X)
        return X

    def clone(self) -> 'AugmentationCallback':
        return AugmentationCallback(self.augmentations, self.repeats)

    def to_dict(self) -> dict:
        return {'augmentations': [a.to_dict() for a in self.augmentations], 'repeats': self.repeats}
