from collections.abc import Sequence
from typing import Dict, List, Literal, Optional, Tuple
from pathlib import Path
import numpy as np
import scipy.io as sio
import mne

from src.config.env import DatasetPaths
from src.data.recording import Markers, Recording
from src.datasets.core.base_imaged_speech_dataset import BaseImagedSpeechDataset


class KaraOne(BaseImagedSpeechDataset):
    """
    KaraOne: Phonological Categories in Imagined and Articulated Speech.
    60 channels, 14 subjects, 1000 Hz, 11 phonemic/word prompts.
    ~165 trials per subject.

    Source: https://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html
    Zhao & Rudzicz (2015). Classifying phonological categories in imagined
    and articulated speech. ICASSP 2015.
    """

    EEG_CHANNELS: List[str] = [
        'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ',
        'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2',
        'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4',
        'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6',
        'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8',
        'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8', 'O1', 'OZ', 'O2',
    ]

    EXCLUDE_CHANNELS: List[str] = [
        'M1', 'M2', 'EKG', 'EMG', 'Trigger', 'VEO', 'HEO', 'CB1', 'CB2',
    ]

    SUBJECT_MAP: Dict[int, str] = {
        1: 'MM05', 2: 'MM08', 3: 'MM09', 4: 'MM10', 5: 'MM11',
        6: 'MM12', 7: 'MM14', 8: 'MM15', 9: 'MM16', 10: 'MM18',
        11: 'MM19', 12: 'MM20', 13: 'MM21', 14: 'P02',
    }

    _DATA_SUBPATH = Path('p/spoclab/users/szhao/EEG/data')

    SUBJECTS     = tuple(range(1, 15))
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 4.9   # the thinking phase, the default (see task_duration)
    # In the recordings thinking lasts 4.84 to 5.05 s and clearing mostly the same (down to 3.35 s):
    # both about 5 s, cut at 4.9 s. Speaking lasts from 1.4 s to minutes, so it has no fixed duration.
    PHASE_DURATIONS: Dict[str, Optional[float]] = {'thinking': 4.9, 'clearing': 4.9, 'speaking': None}
    CHANNELS     = {
        'eeg': tuple(EEG_CHANNELS),
        'eog': ('VEO', 'HEO'),
        'ecg': ('EKG',),
        'emg': ('EMG',),
        'misc': ('M1', 'M2', 'CB1', 'CB2'),   # mastoid and cerebellar electrodes, left out of the EEG
    }
    CLASSES      = ('/diy/', '/iy/', '/m/', '/n/', '/piy/', '/tiy/', '/uw/', 'gnaw', 'knew', 'pat', 'pot')

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Optional[Sequence[str]] = None,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
        *,
        phase: Literal['thinking', 'speaking', 'clearing'] = 'thinking',
        tmin: float = 0.0,
        tmax: float = 4.9,
    ):
        data_path = Path(data_path) if data_path else DatasetPaths.karaone()

        super().__init__(
            data_path=data_path,
            subjects=subjects,
            sessions=(),
            resample=1000.0,
            tmin=tmin,
            tmax=tmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )
        self.phase = phase
        self._valid_classes: set[str] = set(self._class_names)

    def _subject_base(self, subject_id: int) -> Path:
        return Path(self.data_path) / self._DATA_SUBPATH / self.SUBJECT_MAP[subject_id]

    def _find_cnt(self, subject_dir: Path) -> Path:
        cnt_files = list(subject_dir.glob('*.cnt'))
        if not cnt_files:
            raise FileNotFoundError(f'No .cnt file in {subject_dir}')
        return cnt_files[0]

    @property
    def n_times(self) -> int:
        return int((self.tmax - self.tmin) * self.sfreq)  # load() slices exactly this many samples

    @property
    def task_duration(self) -> Optional[float]:
        return self.PHASE_DURATIONS[self.phase]

    def get_data_path(self, subject: int) -> Path:
        return self._subject_base(subject)

    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        """The whole .cnt recording (every channel but the trigger), one marker at the start of the
        phase in each trial of the selected classes."""
        base = self._subject_base(subject_id)
        if not base.exists():
            raise FileNotFoundError(f'Subject directory not found: {base}')
        raw = mne.io.read_raw_cnt(str(self._find_cnt(base)), preload=True, verbose=False)
        raw.drop_channels([ch for ch in ('Trigger',) if ch in raw.ch_names])
        sfreq = raw.info['sfreq']
        inds = sio.loadmat(str(base / 'epoch_inds.mat'), simplify_cells=True)[f'{self.phase}_inds']
        prompts = sio.loadmat(str(base / 'all_features_simple.mat'), simplify_cells=True)['all_features']['prompts']
        trials = [(idx[0] / sfreq, prompt) for prompt, idx in zip(prompts, inds) if prompt in self._valid_classes]
        return [Recording(
            data=raw.get_data(), sfreq=sfreq, channel_names=list(raw.ch_names),
            channel_types=self._channel_types(raw.ch_names, raw.get_channel_types()), unit='V',
            markers=Markers([t[0] for t in trials], [t[1] for t in trials], self.task_duration), subject=subject_id,
        )]

    def _load_subject(self, subject_id: int) -> Tuple[np.ndarray, np.ndarray]:
        base = self._subject_base(subject_id)
        if not base.exists():
            raise FileNotFoundError(f'Subject directory not found: {base}')

        raw = mne.io.read_raw_cnt(str(self._find_cnt(base)), preload=True, verbose=False)
        raw.drop_channels([ch for ch in self.EXCLUDE_CHANNELS if ch in raw.ch_names])
        raw.filter(l_freq=1.0, h_freq=50.0, verbose=False)
        data = self._select_channels(raw.get_data(), raw.ch_names)  # (n_channels, n_samples)

        inds    = sio.loadmat(str(base / 'epoch_inds.mat'), simplify_cells=True)
        epoch_inds = inds[f'{self.phase}_inds']

        feat    = sio.loadmat(str(base / 'all_features_simple.mat'), simplify_cells=True)
        prompts = feat['all_features']['prompts']

        n_times = self.n_times
        all_X, all_y = [], []

        for prompt, idx in zip(prompts, epoch_inds):
            if prompt not in self._valid_classes:
                continue
            start = int(idx[0] + self.tmin * self.sfreq)
            end   = start + n_times
            if end > data.shape[1]:
                continue
            all_X.append(data[:, start:end].astype(np.float32))
            all_y.append(prompt)

        if not all_X:
            raise RuntimeError(f'No trials loaded for subject {subject_id}')

        return np.stack(all_X), np.array(all_y)

    def load(self) -> None:
        all_X, all_y, all_subjects = [], [], []

        for subject_id in self.subjects:
            try:
                X, y = self._load_subject(subject_id)
                all_X.append(X)
                all_y.append(y)
                all_subjects.extend([subject_id] * len(X))
                print(f'  {self.SUBJECT_MAP[subject_id]}: {X.shape}')
            except Exception as e:
                print(f'  Warning: {self.SUBJECT_MAP[subject_id]} failed - {e}')

        if not all_X:
            raise RuntimeError('No data loaded.')

        self.X = np.concatenate(all_X, axis=0)
        self.y = np.concatenate(all_y, axis=0)
        self._subjects_per_trial = np.array(all_subjects)

    @staticmethod
    def load_features(
        data_path: str,
        subject_id: str,
        phase: str = 'thinking',
        classes: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load pre-extracted features from all_features_simple.mat.
        Returns X: (n_trials, 60*45), y: (n_trials,)
        """
        base    = Path(data_path) / KaraOne._DATA_SUBPATH / subject_id
        feat    = sio.loadmat(str(base / 'all_features_simple.mat'), simplify_cells=True)
        af      = feat['all_features']
        feats   = af['eeg_features'][f'{phase}_feats']
        prompts = af['prompts']

        valid = set(classes) if classes else set(KaraOne.CLASSES)
        all_X, all_y = [], []
        for trial_feat, prompt in zip(feats, prompts):
            if prompt not in valid:
                continue
            all_X.append(trial_feat.flatten())
            all_y.append(prompt)

        return np.array(all_X, dtype=np.float32), np.array(all_y)

if __name__ == '__main__':
    dataset = KaraOne(subjects=[14], phase='thinking')
    X, y = dataset.get_data()
    print(f'X: {X.shape}')
    print(f'y unique: {np.unique(y)}')
    print(f'specs: {dataset.specs}')
