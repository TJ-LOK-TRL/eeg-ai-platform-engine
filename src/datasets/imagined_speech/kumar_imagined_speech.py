from abc import ABC
from collections.abc import Sequence
from typing import List, Literal, Optional, Tuple
from pathlib import Path
import numpy as np
import mne

from src.config.env import DatasetPaths
from src.data.recording import Markers, Recording
from src.datasets.core.base_imaged_speech_dataset import BaseImagedSpeechDataset

_EEG_CHANNELS = (
    'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
    'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4',
)
# The other channels of the Emotiv export: contact quality, gyroscope, counters and time stamps.
_MISC_CHANNELS = (
    'COUNTER', 'INTERPOLATED', 'RAW_CQ', 'GYROX', 'GYROY', 'MARKER', 'SYNC', 'TIME_STAMP_s', 'TIME_STAMP_ms',
    'CQ_AF3', 'CQ_F7', 'CQ_F3', 'CQ_FC5', 'CQ_T7', 'CQ_P7', 'CQ_O1', 'CQ_O2', 'CQ_P8', 'CQ_T8', 'CQ_FC6',
    'CQ_F4', 'CQ_F8', 'CQ_AF4', 'CQ_CMS', 'CQ_DRL',
)


class BaseKumarImagedSpeech(BaseImagedSpeechDataset, ABC):
    """
    Kumar et al. 2018 - Envisioned Speech Recognition using EEG.
    14 channels (Emotiv EPOC), 128 Hz, 10s trials.

    The release holds 3 tasks in separate folders, each one a dataset of its own:
    digit (0-9), character (10 letters) and image (10 objects). The subject numbering
    is shared (same people, checked in the EDF headers) but each task lacks different
    subjects, so every task is a subclass with its own SUBJECTS and CLASSES.

    Source: https://www.kaggle.com/datasets/ignazio/kumars-eeg-imagined-speech
    Kumar et al. (2018). Envisioned speech recognition using EEG sensors.
    Personal and Ubiquitous Computing, 22, pp.185-199.
    """

    TASK_DIR: str  # folder of the task inside data_path, set by each subclass

    _TARGET_SAMPLES: int = 1280  # 10s * 128Hz

    def __init__(
        self,
        data_path: Optional[str],
        subjects: Sequence[int],
        classes: Sequence[str],
        channel_types: Optional[Sequence[str]],
        channels: Optional[List[str]],
    ):
        data_path = Path(data_path) if data_path else DatasetPaths.kumar()

        super().__init__(
            data_path=data_path,
            subjects=subjects,
            sessions=(),
            resample=128.0,
            tmin=0.0,
            tmax=self._TARGET_SAMPLES / 128.0,  # 10.0s: fixed epoch length from dataset
            class_names=list(classes),
            channel_types=channel_types,
            channels=channels,
        )
        self._valid_classes: set[str] = set(self._class_names)

    @property
    def n_times(self) -> int:
        return self._TARGET_SAMPLES  # load() crops or zero-pads every recording to this length

    def get_data_path(self, subject: int) -> Path:
        return Path(self.data_path) / self.TASK_DIR

    def _normalize_label(self, raw_label: str) -> str:
        return raw_label.lower()

    def _parse_filename(self, filename: str) -> Tuple[int, str]:
        stem  = Path(filename).stem                                  # 'name0_A'
        parts = stem.split('_', 1)                                   # ['name0', 'A']
        subject_id = int(parts[0].replace('name', '')) + 1          # 0-indexed -> 1-indexed
        return subject_id, self._normalize_label(parts[1])

    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        """One recording per EDF file of the subject (each file holds one trial, of its own length),
        every channel, its marker at the start."""
        recordings = []
        for edf_path in sorted((Path(self.data_path) / self.TASK_DIR).glob('*.edf')):
            file_subject, label = self._parse_filename(edf_path.name)
            if file_subject != subject_id or label not in self._valid_classes:
                continue
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            recordings.append(Recording(
                data=raw.get_data(), sfreq=raw.info['sfreq'], channel_names=list(raw.ch_names),
                channel_types=self._channel_types(raw.ch_names, raw.get_channel_types()), unit='V',
                markers=Markers([0.0], [label], self.task_duration), subject=subject_id, run=edf_path.stem,
            ))
        return recordings

    def load(self) -> None:
        task_dir  = Path(self.data_path) / self.TASK_DIR
        edf_files = sorted(task_dir.glob('*.edf'))

        if not edf_files:
            raise FileNotFoundError(f'No EDF files found in {task_dir}')

        all_X, all_y, all_subjects = [], [], []

        for edf_path in edf_files:
            try:
                subject_id, label = self._parse_filename(edf_path.name)
                if subject_id not in set(self.subjects):
                    continue
                if label not in self._valid_classes:
                    continue

                raw  = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
                data = self._select_channels(raw.get_data(), raw.ch_names)  # (n_channels, n_times)

                if data.shape[1] >= self._TARGET_SAMPLES:
                    data = data[:, :self._TARGET_SAMPLES]
                else:
                    pad  = np.zeros((data.shape[0], self._TARGET_SAMPLES - data.shape[1]))
                    data = np.concatenate([data, pad], axis=1)

                all_X.append(data)
                all_y.append(label)
                all_subjects.append(subject_id)

            except Exception as e:
                print(f'  Warning: skipping {edf_path.name} - {e}')

        if not all_X:
            raise RuntimeError('No data loaded.')

        self.X = np.stack(all_X).astype(np.float32)
        self.y = np.array(all_y)
        self._subjects_per_trial = np.array(all_subjects)
        print(f'  Loaded: {self.X.shape}')


class KumarImagedSpeechDigit(BaseKumarImagedSpeech):
    """Kumar 2018, digit task: imagined digits 0-9. Subjects 3 and 19 have no recordings."""

    TASK_DIR = 'Digit'

    SUBJECTS     = (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25)
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 128.0
    TASK_DURATION = 10.0
    CHANNELS     = {'eeg': _EEG_CHANNELS, 'misc': _MISC_CHANNELS}
    CLASSES      = ('0', '1', '2', '3', '4', '5', '6', '7', '8', '9')

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Sequence[Literal['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']] = CLASSES,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
    ):
        super().__init__(data_path, subjects, classes, channel_types, channels)


class KumarImagedSpeechCharacter(BaseKumarImagedSpeech):
    """Kumar 2018, character task: 10 imagined letters. Subjects 24 and 25 have no recordings."""

    TASK_DIR = 'Char'

    SUBJECTS     = tuple(range(1, 24))
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 128.0
    TASK_DURATION = 10.0
    CHANNELS     = {'eeg': _EEG_CHANNELS, 'misc': _MISC_CHANNELS}
    CLASSES      = ('A', 'C', 'F', 'H', 'J', 'M', 'P', 'S', 'T', 'Y')

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Sequence[Literal['A', 'C', 'F', 'H', 'J', 'M', 'P', 'S', 'T', 'Y']] = CLASSES,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
    ):
        super().__init__(data_path, subjects, classes, channel_types, channels)

    def _normalize_label(self, raw_label: str) -> str:
        return raw_label.upper()


class KumarImagedSpeechImage(BaseKumarImagedSpeech):
    """Kumar 2018, image task: 10 imagined objects. Subjects 24 and 25 have no recordings."""

    TASK_DIR = 'Image'

    SUBJECTS     = tuple(range(1, 24))
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 128.0
    TASK_DURATION = 10.0
    CHANNELS     = {'eeg': _EEG_CHANNELS, 'misc': _MISC_CHANNELS}
    CLASSES      = ('apple', 'car', 'dog', 'gold', 'mobile', 'rose', 'scooter', 'tiger', 'wallet', 'watch')

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Sequence[Literal[
            'apple', 'car', 'dog', 'gold', 'mobile', 'rose', 'scooter', 'tiger', 'wallet', 'watch',
        ]] = CLASSES,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
    ):
        super().__init__(data_path, subjects, classes, channel_types, channels)


if __name__ == '__main__':
    dataset = KumarImagedSpeechDigit()
    X, y = dataset.get_data()
    print(f'X: {X.shape}')
    print(f'y unique: {np.unique(y)}')
    print(f'specs: {dataset.specs}')
