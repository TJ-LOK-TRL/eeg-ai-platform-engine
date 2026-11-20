# src/evaluation/evaluators/holdout_split.py
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class HoldoutTrials:
    """The trials a holdout split divides: a subject's trials, or an evaluation's training trials."""
    y:        np.ndarray    # label of each trial
    subjects: np.ndarray    # subject of each trial
    sessions: np.ndarray    # session of each trial ('' without sessions)
    order:    np.ndarray    # position of each trial in the dataset, the order the trials were recorded in


class HoldoutSplit(ABC):
    """Which trials are held out (to test or to validate) and which are kept (to train)."""

    @abstractmethod
    def split(self, trials: HoldoutTrials, ratio: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
        """Indices into the trials: those kept, then those held out (about the fraction ratio)."""


@dataclass
class RandomHoldout(HoldoutSplit):
    """A random fraction of the trials, stratified by class unless stratify is False (sklearn's train_test_split)."""
    stratify: bool = True

    def split(self, trials: HoldoutTrials, ratio: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
        kept, held_out = train_test_split(np.arange(len(trials.y)), test_size=ratio,
                                          stratify=trials.y if self.stratify else None, random_state=random_state)
        return kept, held_out


def _in_recording_order(trials: HoldoutTrials, per_class: bool) -> Iterator[np.ndarray]:
    """The indices of each subject's trials (of each class, with per_class), in recording order."""
    for subject in np.unique(trials.subjects):
        for cls in (np.unique(trials.y) if per_class else [None]):
            in_group = (trials.subjects == subject) & ((trials.y == cls) if cls is not None else True)
            idx = np.flatnonzero(in_group)
            yield idx[np.argsort(trials.order[idx], kind='stable')]


def _kept_and_held_out(held_out: list, n_trials: int, split: HoldoutSplit) -> Tuple[np.ndarray, np.ndarray]:
    if not held_out:
        raise ValueError(f'{split!r} holds out no trial.')
    held_out = np.sort(held_out)
    return np.setdiff1d(np.arange(n_trials), held_out), held_out


@dataclass
class LastTrialsHoldout(HoldoutSplit):
    """
    The last trials in recording order: the last round(ratio * n) of each subject's n trials,
    or, with per_class, of each subject's trials of each class.
    """
    per_class: bool = False

    def split(self, trials: HoldoutTrials, ratio: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
        held_out = []
        for idx in _in_recording_order(trials, self.per_class):
            held_out.extend(idx[len(idx) - int(round(ratio * len(idx))):])
        return _kept_and_held_out(held_out, len(trials.y), self)


@dataclass
class BlockHoldout(HoldoutSplit):
    """
    One of n_blocks contiguous blocks in recording order: each subject's trials (of each class,
    with per_class) are cut into n_blocks near-equal contiguous blocks, the first ones one trial
    longer when they do not divide evenly, and block number `block` is held out (negative counts
    from the end). The ratio is not used: a block is about 1 / n_blocks of the trials.
    """
    n_blocks:  int  = 3
    block:     int  = -1
    per_class: bool = False

    def __post_init__(self):
        if isinstance(self.n_blocks, bool) or not isinstance(self.n_blocks, int) or self.n_blocks < 2:
            raise ValueError(f'n_blocks must be an integer of at least 2, got {self.n_blocks!r}.')
        if isinstance(self.block, bool) or not isinstance(self.block, int) or not -self.n_blocks <= self.block < self.n_blocks:
            raise ValueError(f'block must be between {-self.n_blocks} and {self.n_blocks - 1}, got {self.block!r}.')

    def split(self, trials: HoldoutTrials, ratio: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
        held_out = []
        for idx in _in_recording_order(trials, self.per_class):
            held_out.extend(np.array_split(idx, self.n_blocks)[self.block])
        return _kept_and_held_out(held_out, len(trials.y), self)
