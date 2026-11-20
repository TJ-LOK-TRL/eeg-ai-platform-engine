# src/datasets/dummy_dataset.py
"""
DummySyntheticDataset
----------------------
In-memory random EEG-shaped dataset. No external data, no MNE/MOABB
download, no disk I/O - generates X/y directly in load(). Meant for
smoke-testing the benchmark pipeline itself (parallelism, checkpointing,
caching, reporting) quickly and deterministically. Accuracy numbers are
meaningless (random data, random labels) - only use it to validate that the
pipeline runs end to end.

Usable from Python directly, or from a benchmark YAML like any other
BaseDataset subclass under src/datasets/ (auto-discovered by
AutoDiscoveryRegistry). get_raw() gives one recording per subject, its
trials back to back, so EventEpoching() cuts them again:

    - name: DummySmoke
      dataset:
        DummySyntheticDataset: {subjects: [1, 2], n_trials_per_subject: 20, n_channels: 4,
                                n_times: 64, n_classes: 2, sfreq: 128.0, seed: 0}
      preprocessing:
        trials:
          epoching: {EventEpoching: {}}
"""

from collections.abc import Sequence
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.data.recording import Markers, Recording, RecordingSpecs
from src.datasets.core.base_dataset import BaseDataset
from src.datasets.core.paradigm import Paradigm


class DummySyntheticDataset(BaseDataset):
    """Synthetic, in-memory dataset for fast pipeline smoke tests."""

    SUBJECTS     = None      # synthetic: any subject id can be generated
    SESSIONS     = ('0',)
    NATIVE_SFREQ = None      # synthetic: the rate is the 'sfreq' constructor parameter
    TASK_DURATION = None  # synthetic: the trial length comes from the constructor
    PARADIGM     = Paradigm.MI
    CHANNELS     = {
        'eeg': tuple((f'ch{i}' for i in range(64))),
    }
    CLASSES      = tuple((f'class{i}' for i in range(8)))

    def __init__(
        self,
        subjects: Sequence[int] = (1, 2),
        sessions: Sequence[str] = SESSIONS,
        n_trials_per_subject: int = 20,
        n_channels: int = 4,
        n_times: int = 64,
        n_classes: int = 2,
        sfreq: float = 128.0,
        seed: int = 0,
    ) -> None:
        super().__init__(subjects=subjects, sessions=sessions)
        self._n_trials_per_subject = n_trials_per_subject
        self._n_channels_ = n_channels
        self._n_times_ = n_times
        self._n_classes_ = n_classes
        self._sfreq_ = sfreq
        self._seed = seed

    @property
    def class_names(self) -> List[str]:
        return [f'class{i}' for i in range(self._n_classes_)]

    @property
    def channel_names(self) -> List[str]:
        return [f'ch{i}' for i in range(self._n_channels_)]

    @property
    def sfreq(self) -> float:
        return self._sfreq_

    @property
    def tmin(self) -> float:
        return 0.0

    @property
    def tmax(self) -> float:
        return self._n_times_ / self._sfreq_

    @property
    def n_times(self) -> int:
        return self._n_times_

    @property
    def subjects_per_trial(self) -> np.ndarray:
        return np.repeat(np.array(self._subjects), self._n_trials_per_subject)

    @property
    def sessions_per_trial(self) -> np.ndarray:
        n = len(self._subjects) * self._n_trials_per_subject
        return np.array([self._sessions[0]] * n)

    def get_data_path(self, subject: int) -> List[Path]:
        return []

    @property
    def task_duration(self) -> float:
        return self._n_times_ / self._sfreq_

    @property
    def recording_specs(self) -> RecordingSpecs:
        return RecordingSpecs(sfreq=self._sfreq_, channel_names=self.channel_names,
                              channel_types=['eeg'] * self._n_channels_, task_duration=self.task_duration)

    def get_raw(self, subjects: Optional[Sequence[int]] = None) -> List[Recording]:
        """One random recording per subject: its trials back to back, each marked at its start."""
        recordings = []
        for subject in subjects if subjects is not None else self.subjects:
            rng = np.random.default_rng([self._seed, subject])
            n = self._n_trials_per_subject
            recordings.append(Recording(
                data=rng.standard_normal((self._n_channels_, n * self._n_times_)), sfreq=self._sfreq_,
                channel_names=self.channel_names, channel_types=['eeg'] * self._n_channels_, unit='uV',
                markers=Markers(np.arange(n) * self.task_duration, [f'class{i % self._n_classes_}' for i in range(n)],
                                self.task_duration),
                subject=subject, session=self._sessions[0],
            ))
        return recordings

    def load(self) -> None:
        rng = np.random.default_rng(self._seed)
        n = len(self._subjects) * self._n_trials_per_subject
        self.X = rng.standard_normal((n, self._n_channels_, self._n_times_)).astype(np.float32)
        self.y = np.array([i % self._n_classes_ for i in range(n)])

    def preprocess(self) -> None:
        pass
