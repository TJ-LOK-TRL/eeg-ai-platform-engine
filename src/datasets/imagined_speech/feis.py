from collections.abc import Sequence
from typing import List, Literal, Optional, Tuple
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

from src.config.env import DatasetPaths
from src.data.recording import Recording
from src.datasets.core.base_imaged_speech_dataset import BaseImagedSpeechDataset


class FEIS(BaseImagedSpeechDataset):
    """
    FEIS: Fourteen-channel EEG with Imagined Speech.
    14 channels (Emotiv EPOC+), 21 subjects, 16 phonemes, 256 Hz.
    10 trials per phoneme per subject, 5 seconds per trial (1280 samples).

    Source: https://zenodo.org/records/3369178
    Wellington, S., Clayton, J. (2019). doi:10.5281/zenodo.3369178

    Phases: thinking (imagined), speaking (actual), stimuli (heard),
            articulators (fixation), resting (baseline).
    """

    EEG_CHANNELS: List[str] = [
        'F3', 'FC5', 'AF3', 'F7', 'T7', 'P7', 'O1',
        'O2', 'P8', 'T8', 'F8', 'AF4', 'FC6', 'F4',
    ]

    SUBJECTS     = tuple(range(1, 22))
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 256.0
    TASK_DURATION = 5.0
    CHANNELS     = {
        'eeg': tuple(EEG_CHANNELS),
    }
    CLASSES      = (
        'f', 'fleece', 'goose', 'k', 'm', 'n', 'ng', 'p', 's', 'sh', 't', 'thought', 'trap', 'v',
        'z', 'zh',
    )

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Optional[Sequence[str]] = None,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
        *,
        phase: Literal['thinking', 'speaking', 'stimuli', 'articulators', 'resting'] = 'thinking',
    ):
        data_path = Path(data_path) if data_path else DatasetPaths.feis()

        super().__init__(
            data_path=data_path,
            subjects=subjects,
            sessions=(),
            resample=256.0,
            tmin=0.0,
            tmax=1280 / 256.0,  # 5.0s — fixed epoch length from dataset
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )
        self.phase = phase
        self._valid_classes: set[str] = set(self._class_names)

    @property
    def n_times(self) -> int:
        # Every CSV epoch is 5 s at 256 Hz (1280 rows), read as is.
        return 1280

    def get_data_path(self, subject: int) -> Path:
        return Path(self.data_path) / f'{subject:02d}'

    def _load_subject(self, subject_id: int, channels: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Trials (n_trials, n_channels, 1280) of the selected classes, in the order of channels
        (default: channel_names)."""
        zip_path = self.get_data_path(subject_id) / f'{self.phase}.zip'
        if not zip_path.exists():
            raise FileNotFoundError(f'Missing: {zip_path}')

        with zipfile.ZipFile(zip_path) as z:
            with z.open(f'{self.phase}.csv') as f:
                df = pd.read_csv(f)

        df: pd.DataFrame = df[df['Label'].isin(self._valid_classes)]

        all_X, all_y = [], []
        for (label, _epoch), group in df.groupby(['Label', 'Epoch']):
            data = group[channels or self.channel_names].values.T  # (n_channels, n_times)
            all_X.append(data)
            all_y.append(label)

        if not all_X:
            raise RuntimeError(f'No trials loaded for subject {subject_id}')

        return np.stack(all_X).astype(np.float32), np.array(all_y)

    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        channels = list(self.EEG_CHANNELS)
        X, y = self._load_subject(subject_id, channels)
        return self._trial_recordings(X, y, subject_id, channels, unit='uV')

    def load(self) -> None:
        all_X, all_y, all_subjects = [], [], []

        for subject_id in self.subjects:
            if not self.get_data_path(subject_id).exists():
                print(f'  Warning: subject {subject_id:02d} not found, skipping')
                continue
            try:
                X, y = self._load_subject(subject_id)
                all_X.append(X)
                all_y.append(y)
                all_subjects.extend([subject_id] * len(X))
                print(f'  sub-{subject_id:02d}: {X.shape}')
            except Exception as e:
                print(f'  Warning: sub-{subject_id:02d} failed - {e}')

        if not all_X:
            raise RuntimeError('No data loaded.')

        self.X = np.concatenate(all_X, axis=0)
        self.y = np.concatenate(all_y, axis=0)
        self._subjects_per_trial = np.array(all_subjects)

if __name__ == '__main__':
    dataset = FEIS(subjects=[1, 2], classes=['m', 'n', 's', 'f'])
    X, y = dataset.get_data()
    print(f'X: {X.shape}')
    print(f'y unique: {np.unique(y)}')
    print(f'specs: {dataset.specs}')
