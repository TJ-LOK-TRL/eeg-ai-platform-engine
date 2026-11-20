from collections.abc import Sequence
from typing import Dict, List, Literal, Optional, Tuple
from pathlib import Path
import pickle
import numpy as np
import mne

from src.config.env import DatasetPaths
from src.data.recording import Recording
from src.datasets.core.base_imaged_speech_dataset import BaseImagedSpeechDataset


class InnerSpeech(BaseImagedSpeechDataset):
    """
    Inner Speech Dataset — Nieto et al. (2022), Scientific Data.
    128 channels (BioSemi ActiveTwo), 10 subjects, 3 sessions, recorded at 1024 Hz.
    4 classes: up, down, right, left.
    3 conditions: pronounced (0), inner_speech (1), visualized (2).
    Source: Nieto et al. (2022), Table 5 ("Trials' condition").

    Times are relative to the cue onset (tags 31-34), time 0 of the distributed epochs, which
    is 0.5 s into the trial. The trial intervals (paper, trial time) are therefore, in tmin/tmax
    time: concentration -0.5-0, cue 0-0.5, action 0.5-3.0, relax 3.0-4.0 (the epochs end at 4.0,
    before the end of relax). The default window is the action interval.

    derivative: which stored version of the epochs is read. All come from the same pipeline
    (EXG1/EXG2 reference, EMG trial rejection, epochs -0.5 to 4.0 s around the cue) and share the
    layout, the trials and the labels; each lives in its own folder next to the official one:
      'official':        as distributed: 50 Hz notch, 0.5-100 Hz bandpass, ICA (Nieto et al. 2022),
                         decimated to 256 Hz;
      'unfiltered':      without the notch, the bandpass and the ICA, 256 Hz (folder <official>_raw);
      'unfiltered_1024': without the notch, the bandpass, the ICA and the decimation, 1024 Hz
                         (folder <official>_raw_1024);
      'ica':             the official filtering followed by this project's own ICA (fastica) instead
                         of the official one, 256 Hz (folder <official>_ica).
    The last three are built from the raw BDF files by the scripts
    build_inner_speech_{raw,ica}_derivative.py. NATIVE_SFREQ is the official derivative's rate;
    an instance reading another derivative has that derivative's rate. data_path, when given, is
    the folder of the chosen derivative.

    Source: https://openneuro.org/datasets/ds003626
    Nieto et al. (2022). Thinking out loud, an open-access EEG-based BCI
    dataset for inner speech recognition. Scientific Data.
    """

    _CLASS_ID: Dict[str, int] = {'up': 0, 'down': 1, 'right': 2, 'left': 3}
    # derivative -> (suffix of its folder after the official one's name, sampling rate)
    _DERIVATIVES: Dict[str, Tuple[str, float]] = {
        'official': ('', 256.0), 'unfiltered': ('_raw', 256.0),
        'unfiltered_1024': ('_raw_1024', 1024.0), 'ica': ('_ica', 256.0),
    }
    SESSIONS = (1, 2, 3)

    SUBJECTS     = tuple(range(1, 11))
    NATIVE_SFREQ = 256.0  # the official derivative's
    TASK_DURATION = 2.5   # the action interval
    EPOCH_WINDOW = (-0.5, 4.0)  # time span of the distributed -epo.fif files (s)
    ACTION_ONSET = 0.5          # start of the action interval, after the cue (s)
    CHANNELS     = {
        'eeg': tuple((f'A{i}' for i in range(1, 33))) + tuple((f'B{i}' for i in range(1, 33))) + tuple((f'C{i}' for i in range(1, 33))) + tuple((f'D{i}' for i in range(1, 33))),
    }
    CLASSES      = ('up', 'down', 'right', 'left')

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Optional[Sequence[str]] = None,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
        *,
        condition: Literal[0, 1, 2] = 0,  # 0=pronounced, 1=inner speech, 2=visualized (Nieto et al. 2022, Table 5)
        sessions: Sequence[int] = (1, 2, 3),
        tmin: float = 0.5,
        tmax: float = 3.0,
        remove_emg_trials: bool = True,
        derivative: Literal['official', 'unfiltered', 'unfiltered_1024', 'ica'] = 'official',
    ):
        if derivative not in self._DERIVATIVES:
            raise ValueError(f'derivative must be one of {list(self._DERIVATIVES)}, got {derivative!r}.')
        suffix, self.NATIVE_SFREQ = self._DERIVATIVES[derivative]
        if data_path:
            data_path = Path(data_path)
        else:
            official = DatasetPaths.inner_speech()
            data_path = official.with_name(official.name + suffix)

        super().__init__(
            data_path=data_path,
            subjects=subjects,
            sessions=(),
            resample=self.NATIVE_SFREQ,
            tmin=tmin,
            tmax=tmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )
        self.condition = condition
        self.derivative = derivative
        self._sessions = list(sessions)
        self.remove_emg_trials = remove_emg_trials
        self._valid_classes: set[str] = set(self._class_names)
        self._valid_class_ids: set[int] = {self._CLASS_ID[c] for c in self._valid_classes}

    @property
    def n_times(self) -> int:
        # load() crops the -epo.fif epochs, which MNE clips to EPOCH_WINDOW (both ends included).
        start = max(self.tmin, self.EPOCH_WINDOW[0])
        stop  = min(self.tmax, self.EPOCH_WINDOW[1])
        return int(round((stop - start) * self.NATIVE_SFREQ)) + 1

    def get_data_path(self, subject: int) -> Path:
        return Path(self.data_path) / f'sub-{subject:02d}'

    def _session_path(self, subject_id: int, session: int) -> Path:
        return self.get_data_path(subject_id) / f'ses-0{session}'

    def _read_session(self, subject_id: int, session: int, crop: bool) -> Tuple[np.ndarray, List[str], np.ndarray]:
        """The session's trials of the selected condition and classes, EMG trials removed when
        asked: (n_trials, n_file_channels, n_times), the file's channel names, labels. crop cuts
        them to tmin-tmax; otherwise they span the whole stored epoch (EPOCH_WINDOW)."""
        ses_path = self._session_path(subject_id, session)
        sub_str  = f'sub-{subject_id:02d}'

        epo_path    = ses_path / f'{sub_str}_ses-0{session}_eeg-epo.fif'
        events_path = ses_path / f'{sub_str}_ses-0{session}_events.dat'
        report_path = ses_path / f'{sub_str}_ses-0{session}_report.pkl'

        if not epo_path.exists():
            raise FileNotFoundError(f'Missing: {epo_path}')

        epochs = mne.read_epochs(str(epo_path), preload=True, verbose=False)
        if crop:
            epochs.crop(tmin=self.tmin, tmax=self.tmax)

        with open(events_path, 'rb') as f:
            events = pickle.load(f)  # (n_trials, 4): [sample, class, condition, session]

        condition_mask = events[:, 2] == self.condition
        class_mask     = np.isin(events[:, 1], list(self._valid_class_ids))
        mask           = condition_mask & class_mask

        X = epochs.get_data()[mask]
        y = events[mask, 1]

        if self.remove_emg_trials and report_path.exists():
            with open(report_path, 'rb') as f:
                report = pickle.load(f)
            emg_trials = report.get('EMG_trials', [])
            if len(emg_trials) > 0:
                all_indices = np.where(condition_mask)[0]
                emg_set     = set(int(e) for e in emg_trials)
                keep        = np.array([
                    i for i, orig_idx in enumerate(all_indices)
                    if orig_idx not in emg_set
                ])
                if len(keep) > 0:
                    X, y = X[keep], y[keep]

        return X, list(epochs.ch_names), y

    def _load_session(self, subject_id: int, session: int) -> Tuple[np.ndarray, np.ndarray]:
        X, names, y = self._read_session(subject_id, session, crop=True)
        return self._select_channels(X, names).astype(np.float32), y

    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        """One recording per stored epoch (EPOCH_WINDOW around the cue), its marker at the start of
        the action interval."""
        recordings = []
        for session in [s for s in self.SESSIONS if s in self._sessions]:
            X, names, y = self._read_session(subject_id, session, crop=False)
            recordings += self._trial_recordings(X, y, subject_id, names, unit='V',
                                                 onset=self.ACTION_ONSET - self.EPOCH_WINDOW[0], session=str(session))
        return recordings

    def _load_subject(self, subject_id: int) -> Tuple[np.ndarray, np.ndarray]:
        all_X, all_y = [], []
        for session in self._sessions:
            try:
                X, y = self._load_session(subject_id, session)
                all_X.append(X)
                all_y.append(y)
            except FileNotFoundError as e:
                print(f'    Warning: {e}')

        if not all_X:
            raise RuntimeError(f'No data loaded for subject {subject_id}')

        return np.concatenate(all_X), np.concatenate(all_y)

    def load(self) -> None:
        all_X, all_y, all_subjects = [], [], []

        for subject_id in self.subjects:
            try:
                X, y = self._load_subject(subject_id)
                all_X.append(X)
                all_y.append(y)
                all_subjects.extend([subject_id] * len(X))
                print(f'  sub-{subject_id:02d}: {X.shape}, classes: {np.unique(y)}')
            except Exception as e:
                print(f'  Warning: sub-{subject_id:02d} failed - {e}')

        if not all_X:
            raise RuntimeError('No data loaded.')

        self.X = np.concatenate(all_X, axis=0)
        self.y = np.concatenate(all_y, axis=0)
        self._subjects_per_trial = np.array(all_subjects)

if __name__ == '__main__':
    dataset = InnerSpeech(subjects=[1, 2], condition=0)
    X, y = dataset.get_data()
    print(f'X: {X.shape}')
    print(f'y unique: {np.unique(y)}')
    print(f'specs: {dataset.specs}')
