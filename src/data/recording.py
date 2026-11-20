# src/data/recording.py
"""
Continuous EEG as a source stores it: one recording per stored segment (a run, a session, or a
single trial when the source keeps only cut trials), with the trial markers inside it.
"""
from dataclasses import dataclass, field, replace
from typing import List, Literal, Optional, Sequence

import numpy as np

Unit = Literal['V', 'uV']


@dataclass(frozen=True)
class Markers:
    """
    Trials inside one recording: each one's onset in seconds from the recording's first sample,
    its label, and how many seconds its task lasts (NaN when the source gives no fixed duration).
    """
    onsets:    np.ndarray
    labels:    np.ndarray
    durations: Optional[np.ndarray] = None   # one per onset, or one for all; None: unknown

    def __post_init__(self) -> None:
        onsets = np.asarray(self.onsets, dtype=np.float64)
        durations = np.full(onsets.shape, np.nan) if self.durations is None else self.durations
        object.__setattr__(self, 'onsets', onsets)
        object.__setattr__(self, 'labels', np.asarray(self.labels))
        object.__setattr__(self, 'durations', np.broadcast_to(np.asarray(durations, dtype=np.float64), onsets.shape))
        if self.onsets.shape != self.labels.shape or self.onsets.ndim != 1:
            raise ValueError(f'onsets and labels must be 1-D and of equal length, '
                             f'got {self.onsets.shape} and {self.labels.shape}.')

    def __len__(self) -> int:
        return len(self.onsets)

    def shifted(self, seconds: float) -> 'Markers':
        return Markers(self.onsets + seconds, self.labels, self.durations)

    @staticmethod
    def concatenate(markers: Sequence['Markers']) -> 'Markers':
        return Markers(np.concatenate([m.onsets for m in markers]), np.concatenate([m.labels for m in markers]),
                       np.concatenate([m.durations for m in markers]))


@dataclass(frozen=True)
class Recording:
    """One continuous segment of multichannel signal."""
    data:          np.ndarray                 # (n_channels, n_times)
    sfreq:         float
    channel_names: List[str]
    channel_types: List[str]                  # 'eeg', 'eog', 'emg', 'misc', ... per channel
    unit:          Unit                       # of data, as the source stores it
    markers:       Markers = field(default_factory=lambda: Markers(np.empty(0), np.empty(0)))
    subject:       int = 0
    session:       str = ''
    run:           str = ''

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError(f'data must be (n_channels, n_times), got shape {self.data.shape}.')
        if not len(self.channel_names) == len(self.channel_types) == self.data.shape[0]:
            raise ValueError(f'{self.data.shape[0]} channels in data, {len(self.channel_names)} names, '
                             f'{len(self.channel_types)} types.')

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def n_times(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        """Seconds covered: n_times samples, so the next recording would start here."""
        return self.n_times / self.sfreq

    def with_data(
        self,
        data:          np.ndarray,
        sfreq:         Optional[float] = None,
        channel_names: Optional[List[str]] = None,
        channel_types: Optional[List[str]] = None,
        unit:          Optional[Unit] = None,
    ) -> 'Recording':
        """The same recording with new signal; markers stay, as they are in seconds."""
        return replace(
            self, data=data, sfreq=self.sfreq if sfreq is None else sfreq, unit=self.unit if unit is None else unit,
            channel_names=list(self.channel_names if channel_names is None else channel_names),
            channel_types=list(self.channel_types if channel_types is None else channel_types),
        )

    def pick(self, indices: Sequence[int]) -> 'Recording':
        indices = list(indices)
        return self.with_data(self.data[indices], channel_names=[self.channel_names[i] for i in indices],
                              channel_types=[self.channel_types[i] for i in indices])


@dataclass(frozen=True)
class RecordingSpecs:
    """What recordings hold, known without reading them: their channels, their sampling rate, and
    the task duration of their markers (None when the trials have no fixed duration)."""
    sfreq:         float
    channel_names: List[str]
    channel_types: List[str]
    task_duration: Optional[float]
