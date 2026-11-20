# src/augmentation/random_crop.py
from typing import Optional, Tuple, Union

import dataclasses
import numpy as np
import torch

from src.augmentation.base import BaseAugmentation
from src.preprocessing.base_split_step import SplitGroups, SplitSpecs
from src.data.data_specs import DataSpecs

Array = Union[np.ndarray, torch.Tensor]


class RandomCropAugmentation(BaseAugmentation):
    """
    Random cropping during training, a fixed window for evaluation.

    Training:  transform(X, y) cuts one window of `window_size` samples from every trial,
               starting at a random sample in [train_starts[0], train_starts[1]] (every
               start that fits when train_starts is None): one start per trial, or one for
               the whole batch with same_start_per_batch (as IFNet's code draws them). Meant
               to run on every training batch, so each epoch sees new crops; it keeps the
               number of trials and accepts numpy arrays or torch tensors. The starts come from torch's global
               generator, so they follow the run's seed.
    Val/test:  eval_view(X) cuts every trial to the window starting at `eval_start` (centred
               when None). The validation and the test trials are both cut by it, at
               evaluation, so they arrive whole and share one window.
    Split step: it cuts nothing, every split stays whole (so the validation trials can also
               be cropped for training, e.g. a second phase on training + validation); it
               only declares, through output_specs(), n_times=window_size: the input the
               network is built for. The window's starts belong to the training and the
               evaluation, so as a split step only window_size is given.

    All positions are sample indices from the start of the trial.
    """

    def __init__(
        self,
        window_size:  int,
        train_starts: Optional[Tuple[int, int]] = None,
        eval_start:   Optional[int]             = None,
        same_start_per_batch: bool              = False,
    ):
        if window_size < 1:
            raise ValueError(f'window_size must be >= 1, got {window_size}.')
        if train_starts is not None and not 0 <= train_starts[0] <= train_starts[1]:
            raise ValueError(f'train_starts must be (first, last) with 0 <= first <= last, got {train_starts}.')
        if eval_start is not None and eval_start < 0:
            raise ValueError(f'eval_start must be >= 0, got {eval_start}.')
        self.window_size  = window_size
        self.train_starts = tuple(train_starts) if train_starts is not None else None
        self.eval_start   = eval_start
        self.same_start_per_batch = same_start_per_batch

    def _check(self, n_times: int) -> None:
        last = self.train_starts[1] if self.train_starts is not None else 0
        eval_start = self.eval_start if self.eval_start is not None else 0
        if max(last, eval_start) + self.window_size > n_times:
            raise ValueError(f'{self!r} needs windows inside the {n_times}-sample trials.')

    def _train_range(self, n_times: int) -> Tuple[int, int]:
        return self.train_starts if self.train_starts is not None else (0, n_times - self.window_size)

    def transform(self, X: Array, y: Array) -> Tuple[Array, Array]:
        n_trials, n_channels, n_times = X.shape
        self._check(n_times)
        first, last = self._train_range(n_times)
        starts = torch.randint(first, last + 1, (1 if self.same_start_per_batch else n_trials,)).expand(n_trials)
        if isinstance(X, torch.Tensor):
            offsets = torch.arange(self.window_size, device=X.device)
            index = starts.to(X.device)[:, None] + offsets[None, :]
            return torch.gather(X, 2, index[:, None, :].expand(n_trials, n_channels, self.window_size)), y
        index = starts.numpy()[:, None] + np.arange(self.window_size)[None, :]
        return np.take_along_axis(X, index[:, None, :], axis=2), y

    def _eval_crop(self, X: np.ndarray) -> np.ndarray:
        n_times = X.shape[2]
        self._check(n_times)
        start = (n_times - self.window_size) // 2 if self.eval_start is None else self.eval_start
        return X[:, :, start:start + self.window_size]

    def eval_view(self, X: Array) -> Array:
        """The fixed evaluation window of each trial: how the validation and test trials are cut."""
        return self._eval_crop(X)

    def _as_split_step(self, n_times: int) -> None:
        if self.train_starts is not None or self.eval_start is not None or self.same_start_per_batch:
            raise ValueError(f'{self!r} as a split step only declares the window_size the network is built for; '
                             'its starts belong to the crop that trains and evaluates.')
        self._check(n_times)

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        """The network's input: n_times=window_size."""
        self._as_split_step(specs.n_times)
        return dataclasses.replace(specs, n_times=self.window_size)

    def output_split_specs(self, specs: SplitSpecs) -> SplitSpecs:
        """Every split stays whole."""
        self._as_split_step(specs.train.n_times)
        return specs

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        self._as_split_step(X_train.shape[2])
        return X_train, y_train, X_val, y_val, X_test, y_test

    def __repr__(self) -> str:
        same = ', same_start_per_batch=True' if self.same_start_per_batch else ''
        return (f'RandomCropAugmentation(window_size={self.window_size}, '
                f'train_starts={self.train_starts}, eval_start={self.eval_start}{same})')
