from collections.abc import Sequence
from typing import Dict, List, Literal, Optional, Tuple
from pathlib import Path
import numpy as np
import mne

from src.config.env import DatasetPaths
from src.data.recording import Markers, Recording
from src.datasets.core.base_imaged_speech_dataset import BaseImagedSpeechDataset


class RekrutRobot(BaseImagedSpeechDataset):
    """
    Rekrut & Selim (2025) — EEG during spoken and imagined speech interaction with a simulated robot.
    64 channels (Brain Products Live Amp 64), 15 subjects, 500 Hz.
    5 command words: up, left, right, pick, push.
    80 trials per word per paradigm (overt + imagined).

    Source: https://zenodo.org/records/15516012
    Rekrut, M., Selim, A. M., & Krüger, A. (2022). Improving Silent Speech BCI Training Procedures
    Through Transfer from Overt to Silent Speech. IEEE SMC 2022.
    """

    EEG_CHANNELS: List[str] = [
        'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
        'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10',
        'P7', 'P3', 'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'AF7',
        'AF3', 'AF4', 'AF8', 'F5', 'F1', 'F2', 'F6', 'FT9', 'FT7', 'FC3', 'FC4',
        'FT8', 'FT10', 'C5', 'C1', 'C2', 'C6', 'TP7', 'CP3', 'CPz', 'CP4', 'TP8',
        'P5', 'P1', 'P2', 'P6', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    ]

    EVENTS_DICT: Dict[str, int] = {
        'Overt_Up': 11, 'Overt_Left': 12, 'Overt_Right': 13,
        'Overt_Pick': 14, 'Overt_Push': 15,
        'Silent_Up': 21, 'Silent_Left': 22, 'Silent_Right': 23,
        'Silent_Pick': 24, 'Silent_Push': 25,
    }

    SILENT_LABELS: List[str] = ['Silent_Up', 'Silent_Left', 'Silent_Right', 'Silent_Pick', 'Silent_Push']
    OVERT_LABELS:  List[str] = ['Overt_Up', 'Overt_Left', 'Overt_Right', 'Overt_Pick', 'Overt_Push']

    CONFIG: Dict = {
        1:  {'data_to_delete': {'Overt_Up': [73], 'Overt_Left': [25], 'Overt_Right': [5], 'Overt_Pick': [34], 'Overt_Push': [21, 56]}, 'channels_to_drop': None},
        2:  {'data_to_delete': {'Overt_Up': [56], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': []}, 'channels_to_drop': None},
        3:  {'data_to_delete': {'Overt_Up': [36], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': [26, 34]}, 'channels_to_drop': None},
        4:  {'data_to_delete': {'Overt_Up': [40], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': []}, 'channels_to_drop': None},
        5:  {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [70, 71], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': []}, 'channels_to_drop': None},
        6:  {'data_to_delete': {'Overt_Up': [6], 'Overt_Left': [74], 'Overt_Right': [], 'Overt_Pick': [57], 'Overt_Push': [69, 70, 72]}, 'channels_to_drop': None},
        7:  {'data_to_delete': {'Overt_Up': [25, 37, 67, 73], 'Overt_Left': [], 'Overt_Right': [18, 67], 'Overt_Pick': [67], 'Overt_Push': []}, 'channels_to_drop': ['F2', 'F4', 'F6', 'AF4']},
        8:  {'data_to_delete': {'Overt_Up': [18, 45, 64], 'Overt_Left': [], 'Overt_Right': [37, 67], 'Overt_Pick': [45], 'Overt_Push': [23, 59, 71]}, 'channels_to_drop': None},
        9:  {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [18, 34], 'Overt_Push': [10, 39]}, 'channels_to_drop': None},
        10: {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': []}, 'channels_to_drop': None},
        11: {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [], 'Overt_Right': [49], 'Overt_Pick': [], 'Overt_Push': []}, 'channels_to_drop': None},
        12: {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': []}, 'channels_to_drop': None},
        13: {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [], 'Overt_Right': [], 'Overt_Pick': [48], 'Overt_Push': []}, 'channels_to_drop': None},
        14: {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [5], 'Overt_Right': [16, 35], 'Overt_Pick': [34], 'Overt_Push': [39]}, 'channels_to_drop': ['CP5', 'TP7', 'AF3']},
        15: {'data_to_delete': {'Overt_Up': [], 'Overt_Left': [5], 'Overt_Right': [], 'Overt_Pick': [], 'Overt_Push': [26]}, 'channels_to_drop': ['PO10']},
    }

    SUBJECTS     = tuple(range(1, 16))
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 500.0
    TASK_DURATION = 2.0   # the fixation cross, shown while the word is spoken or imagined
    CHANNELS     = {
        'eeg': tuple(EEG_CHANNELS),
        'misc': ('x_dir', 'y_dir', 'z_dir'),   # accelerometer
    }
    CLASSES      = ('up', 'left', 'right', 'pick', 'push')

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Optional[Sequence[str]] = None,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
        *,
        condition: Literal['silent', 'overt', 'both'] = 'silent',
        tmin: float = -0.1,
        tmax: float = 2.1,
    ):
        data_path = Path(data_path) if data_path else DatasetPaths.rekrut()

        super().__init__(
            data_path=data_path,
            subjects=subjects,
            sessions=(),
            resample=500.0,
            tmin=tmin,
            tmax=tmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )
        self.condition = condition

        if condition == 'silent':
            self._active_labels = self.SILENT_LABELS
        elif condition == 'overt':
            self._active_labels = self.OVERT_LABELS
        else:
            self._active_labels = self.SILENT_LABELS + self.OVERT_LABELS

        self._valid_classes: set[str] = set(self._class_names)

    @staticmethod
    def _word_from_label(label: str) -> str:
        return label.split('_')[1].lower()

    def _fif_path(self, subject_id: int) -> Path:
        return Path(self.data_path) / f'participant_{subject_id}.fif'

    @property
    def n_times(self) -> int:
        # mne.Epochs at the native rate, both window ends included.
        return int(round(self.tmax * self.sfreq)) - int(round(self.tmin * self.sfreq)) + 1

    def get_data_path(self, subject: int) -> Path:
        return self._fif_path(subject)

    def _subject_event_id(self) -> Dict[str, int]:
        """Event codes of the selected condition and classes."""
        return {
            k: v for k, v in self.EVENTS_DICT.items()
            if k in self._active_labels and self._word_from_label(k) in self._valid_classes
        }

    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        """The whole recording (every channel), one marker per trial of the selected condition and
        classes."""
        fif_path = self._fif_path(subject_id)
        if not fif_path.exists():
            raise FileNotFoundError(f'Missing: {fif_path}')
        raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose=False)
        events = np.array([e['list'].tolist() for e in raw.info['events']])
        code_to_word = {v: self._word_from_label(k) for k, v in self._subject_event_id().items()}
        events = events[np.isin(events[:, 2], list(code_to_word))]
        types = raw.get_channel_types()
        picks = [i for i, t in enumerate(types) if t != 'stim']
        names = [raw.ch_names[i] for i in picks]
        return [Recording(
            data=raw.get_data(picks=picks), sfreq=raw.info['sfreq'], channel_names=names,
            channel_types=self._channel_types(names, [types[i] for i in picks]), unit='V',
            markers=Markers((events[:, 0] - raw.first_samp) / raw.info['sfreq'],
                            [code_to_word[c] for c in events[:, 2]], self.task_duration),
            subject=subject_id,
        )]

    def _load_subject(self, subject_id: int) -> Tuple[np.ndarray, np.ndarray]:
        fif_path = self._fif_path(subject_id)
        if not fif_path.exists():
            raise FileNotFoundError(f'Missing: {fif_path}')

        raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose=False)
        raw.filter(l_freq=1.0, h_freq=None, verbose=False)

        raw_events = raw.info['events']
        events = np.array([e['list'].tolist() for e in raw_events])

        # filter to active labels whose word is in valid classes
        event_id = self._subject_event_id()

        epochs = mne.Epochs(
            raw, events,
            event_id=event_id,
            tmin=self.tmin,
            tmax=self.tmax,
            preload=True,
            baseline=(-0.1, 0),
            verbose=False,
        )

        # drop accelerometer channels (last 3: x_dir, y_dir, z_dir)
        # by name: the file also holds the accelerometer channels x_dir, y_dir, z_dir
        eeg_data = self._select_channels(epochs.get_data(), epochs.ch_names)  # (n_trials, n_channels, n_times)

        id_to_label = {v: k for k, v in event_id.items()}
        y = np.array([
            self._word_from_label(id_to_label[epochs.events[i, 2]])
            for i in range(len(epochs))
        ])

        return eeg_data.astype(np.float32), y

    def load(self) -> None:
        all_X, all_y, all_subjects = [], [], []

        for subject_id in self.subjects:
            try:
                X, y = self._load_subject(subject_id)
                all_X.append(X)
                all_y.append(y)
                all_subjects.extend([subject_id] * len(X))
                print(f'  Participant {subject_id}: {X.shape}, classes: {np.unique(y)}')
            except Exception as e:
                print(f'  Warning: participant {subject_id} failed - {e}')

        if not all_X:
            raise RuntimeError('No data loaded.')

        self.X = np.concatenate(all_X, axis=0)
        self.y = np.concatenate(all_y, axis=0)
        self._subjects_per_trial = np.array(all_subjects)

if __name__ == '__main__':
    dataset = RekrutRobot(subjects=[1], condition='silent')
    X, y = dataset.get_data()
    print(f'X: {X.shape}')
    print(f'y unique: {np.unique(y)}')
    print(f'specs: {dataset.specs}')
