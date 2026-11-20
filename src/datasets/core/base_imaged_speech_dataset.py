from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import List, Optional

import numpy as np

from src.data.recording import Markers, Recording, Unit
from src.datasets.core.base_dataset import BaseDataset
from src.datasets.core.paradigm import Paradigm

class BaseImagedSpeechDataset(BaseDataset, ABC):
    PARADIGM = Paradigm.IS

    def __init__(
        self,
        data_path: str,
        subjects: Sequence[int],
        sessions: Sequence[str],
        resample: float,
        tmin: float,
        tmax: float,
        class_names: Optional[Sequence[str]] = None,
        channel_types: Optional[Sequence[str]] = None,
        channels: Optional[List[str]] = None,
    ):
        if channel_types is not None and channels is not None:
            raise ValueError("Specify either 'channel_types' or 'channels', not both: "
                             "set channel_types to None to list channels explicitly.")
        if channel_types is None and channels is None:
            raise ValueError("Specify either 'channel_types' or 'channels'.")

        self.data_path = data_path
        self._class_names = class_names if class_names is not None else list(self.CLASSES)
        self._resample = resample
        self._tmin = tmin
        self._tmax = tmax
        self._channel_names = self.resolve_channels(channel_types, channels)

        self._subjects_per_trial: Optional[np.ndarray] = None
        super().__init__(subjects, sessions)
    
    @property
    def tmin(self) -> float:
        return self._tmin

    @property
    def tmax(self) -> float:
        return self._tmax

    
    @property  
    def sessions_per_trial(self) -> np.ndarray:
        if self.X is None:
            raise RuntimeError('Call get_data() first.')
        return np.zeros(len(self.X), dtype=int)
    
    @property
    def subjects_per_trial(self) -> np.ndarray:
        if self._subjects_per_trial is None:
            raise RuntimeError('Call get_data() first.')
        return self._subjects_per_trial
    
    @property
    def class_names(self) -> List[str]:
        return self._class_names

    @property
    def channel_names(self) -> List[str]:
        return list(self._channel_names)
    
    def _select_channels(self, data: np.ndarray, names: Sequence[str]) -> np.ndarray:
        """The channel rows of data (axis -2, one per entry of names, the file's order)
        in the order of channel_names."""
        row = {name: i for i, name in enumerate(names)}
        return np.take(data, [row[name] for name in self.channel_names], axis=-2)

    @property
    def sfreq(self) -> float:
        return self._resample

    def get_raw(self, subjects: Optional[Sequence[int]] = None) -> List[Recording]:
        return [rec for subject in (subjects if subjects is not None else self.subjects)
                for rec in self._subject_recordings(subject)]

    @abstractmethod
    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        """Every recording of one subject, as get_raw() describes."""

    def _trial_recordings(
        self,
        X:             np.ndarray,
        y:             Sequence[str],
        subject_id:    int,
        channel_names: Sequence[str],
        unit:          Unit,
        onset:         float = 0.0,
        session:       str = '',
    ) -> List[Recording]:
        """One recording per stored trial (n_channels, n_times), with its marker at onset seconds."""
        types = self._channel_types(channel_names)
        return [
            Recording(data=x, sfreq=float(self.NATIVE_SFREQ), channel_names=list(channel_names),
                      channel_types=types, unit=unit, markers=Markers([onset], [label], self.task_duration),
                      subject=subject_id, session=session, run=str(i))
            for i, (x, label) in enumerate(zip(X, y))
        ]

    def preprocess(self) -> None:
        pass