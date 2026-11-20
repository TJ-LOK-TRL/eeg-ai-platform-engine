# src/data/trial_set.py
"""Trials cut from recordings: equal-length signals, each with its label, subject and session."""
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from src.data.data_specs import DataSpecs


@dataclass(frozen=True)
class TrialSet:
    X:             np.ndarray        # (n_trials, n_channels, n_times)
    y:             np.ndarray        # (n_trials,)
    subjects:      np.ndarray        # (n_trials,)
    sessions:      np.ndarray        # (n_trials,)
    sfreq:         float
    channel_names: List[str]

    def __post_init__(self) -> None:
        if self.X.ndim != 3:
            raise ValueError(f'X must be (n_trials, n_channels, n_times), got shape {self.X.shape}.')
        n = len(self.X)
        if not len(self.y) == len(self.subjects) == len(self.sessions) == n:
            raise ValueError(f'{n} trials, but {len(self.y)} labels, {len(self.subjects)} subjects and '
                             f'{len(self.sessions)} sessions.')
        if len(self.channel_names) != self.X.shape[1]:
            raise ValueError(f'{self.X.shape[1]} channels in X, {len(self.channel_names)} names.')

    def __len__(self) -> int:
        return len(self.X)

    @property
    def specs(self) -> DataSpecs:
        return DataSpecs(n_channels=self.X.shape[1], n_classes=len(np.unique(self.y)),
                         n_times=self.X.shape[2], sfreq=self.sfreq)

    @staticmethod
    def concatenate(parts: Sequence['TrialSet']) -> 'TrialSet':
        first = parts[0]
        for p in parts[1:]:
            if p.sfreq != first.sfreq or p.channel_names != first.channel_names:
                raise ValueError('trial sets differ in sfreq or channels and cannot be concatenated.')
        return TrialSet(
            X=np.concatenate([p.X for p in parts]), y=np.concatenate([p.y for p in parts]),
            subjects=np.concatenate([p.subjects for p in parts]),
            sessions=np.concatenate([p.sessions for p in parts]),
            sfreq=first.sfreq, channel_names=list(first.channel_names),
        )
