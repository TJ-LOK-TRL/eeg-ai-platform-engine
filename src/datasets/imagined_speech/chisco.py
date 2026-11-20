from collections.abc import Sequence
from typing import Dict, Literal, Optional, List, Tuple
from pathlib import Path
import pickle
import json
import numpy as np

from src.config.env import DatasetPaths
from src.data.recording import Recording
from src.datasets.core.base_imaged_speech_dataset import BaseImagedSpeechDataset


class Chisco(BaseImagedSpeechDataset):
    """
    Chisco: Chinese Imagined Speech Corpus.
    122 channels, 5 subjects, ~5850 trials, 39 semantic categories.
    Preprocessed .pkl files from OpenNeuro ds005170.

    Source: https://openneuro.org/datasets/ds005170
    Zhang et al. (2024). Chisco: An EEG-based BCI dataset for decoding of imagined speech.
    Scientific Data.

    Labels are semantic category strings mapped from phrases via textmaps.json.
    input_features shape per trial: (1, 125, 1651): 125 channels, 1651 samples at 500 Hz
    (official preprocessing resamples the 1000 Hz recording to 500 Hz; the imagined
    speech segment is 5.0-8.3 s of each trial, both endpoints included).
    """

    EEG_CHANNELS: List[str] = [
        'T9', 'FT9', 'FTT9h', 'T7', 'TP7', 'TTP7h', 'C5', 'FTT7h', 'Ft7', 'FFT7h',
        'FC5', 'FCC5h', 'CCP5h', 'TPP5h', 'P7', 'P9', 'P11', 'PO11', 'PO9', 'PPO7',
        'P5', 'CPP5h', 'CP3', 'C3', 'FC3', 'FFC5h', 'F5', 'F7', 'AF7', 'AFF5h',
        'F3', 'FFC3h', 'FCC3h', 'C1', 'CCP3h', 'CPP3h', 'P3', 'PO3', 'POO7', 'POO9h',
        'POO11h', 'I1', 'OI1', 'POO3', 'PO1', 'PPO1', 'CPP1h', 'CP1', 'CCP1h', 'FCC1h',
        'FC1', 'FFC1h', 'F1', 'AF3', 'FP1', 'FPz', 'AFz', 'Fz', 'FCz', 'FCCz',
        'Cz', 'CPPz', 'PPOz', 'POz', 'POOz', 'Oz', 'Iz', 'I2', 'OI2', 'POO4',
        'PO2', 'PPO2', 'CPP2h', 'CP2', 'CCP2h', 'FCC2h', 'FC2', 'FFC2h', 'F2', 'AF4',
        'Fp2', 'AF8', 'AFF6h', 'F4', 'FFC4h', 'FCC4h', 'C2', 'CCP4h', 'CPP4h', 'P4',
        'PO4', 'POO8', 'POO10h', 'POO12h', 'PO12', 'PO10', 'PPO8', 'P6', 'CPP6h', 'CP4',
        'C4', 'FC4', 'FFC6h', 'F6', 'F8', 'FFT8h', 'FC6', 'FCC6h', 'CCP6h', 'TPP8h',
        'P8', 'P10', 'P12', 'TTP8h', 'C6', 'FTT8h', 'FT8', 'T10', 'FT10', 'FTT10h',
        'T8', 'TP8',
    ]

    SPEECH_CHANNELS: List[str] = [
        'F7', 'F5', 'F3', 'FC5', 'FC3', 'FT9', 'T7',
        'TP7', 'CPP5h', 'CP3', 'P7', 'P5', 'P3',
        'C5', 'C3', 'C1', 'Cz', 'FCz',
        'F4', 'F6', 'F8', 'FC4', 'FC6', 'FT8', 'T8',
        'TP8', 'CP4', 'P4', 'P6', 'P8',
    ]

    _NAME_FIX = {
        'FP1': 'Fp1',
        'FP2': 'Fp2',
        'FPz': 'Fpz',
        'Ft7': 'FT7',
        'Ft8': 'FT8',
    }

    SUBJECTS     = (1, 2, 3, 4, 5)
    SESSIONS     = ()  # the loader exposes no session split
    NATIVE_SFREQ = 500.0  # rate of the preprocessed pkl files (recorded at 1000 Hz)
    TASK_DURATION = 3.3   # the imagined speech segment, 5.0 to 8.3 s into the trial
    CHANNELS     = {
        'eeg': tuple(map(_NAME_FIX.get, EEG_CHANNELS, EEG_CHANNELS)),  # standard spelling
    }
    CLASSES      = (
        '自然和天气', '家庭关系和家庭事件', '健康和安全建议', '语言和学习', '金融和付款', '个人信息', '提供和请求帮助', '问候和情感状态', '表演艺术',
        '人际交往和情感表达', '求职和职业发展', '理发和美容护理', '道歉和请求原谅', '饮食和用餐', '交通和出行', '兴趣爱好', '互联网和信息技术',
        '节日和庆祝活动', '衣物和服饰', '询问和个人事务', '娱乐和媒体消费', '教育和学习', '饮食习惯', '时间和日程安排', '情感和人际关系', '预订和旅行安排',
        '个人行为和日常活动', '旅行和行李管理', '旅游和度假', '体育和运动', '设备故障和环境问题', '工作和职场交流', '产品和质量保证', '健康和身体不适',
        '欢迎和感谢', '价格和费用', '健身', '住房和设施', '社交和聚会活动',
    )

    def __init__(
        self,
        data_path: Optional[str] = None,
        subjects: Sequence[int] = SUBJECTS,
        classes: Optional[Sequence[str]] = None,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[List[str]] = None,
        *,
        task: str = 'imagine',
    ):
        data_path = Path(data_path) if data_path else DatasetPaths.chisco()

        super().__init__(
            data_path=data_path,
            subjects=subjects,
            sessions=(),
            resample=500.0,
            tmin=0.0,
            tmax=3.3,  # imagined speech segment 5.0-8.3 s: 1651 samples at 500 Hz
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )
        self.task = task
        self._valid_classes: set[str] = set(self._class_names)
        # Rows of the pkl in the order of channel_names (CHANNELS uses the standard spelling).
        row = {name: i for i, name in enumerate(self.CHANNELS['eeg'])}
        self._channel_indices = [row[name] for name in self.channel_names]

    def _read_label_maps(self) -> None:
        """Phrase -> category index and index -> category name, read at load time (not in __init__)."""
        json_dir = Path(self.data_path) / 'json'
        with open(json_dir / 'textmaps.json') as f:
            self._textmaps: dict = json.load(f)
        with open(json_dir / 'classnumber.json') as f:
            self._idx_to_class: Dict[str, str] = json.load(f)  # {"0": "自然和天气", ...}

    @property
    def n_times(self) -> int:
        # The preprocessed pkl stores the imagined segment 5.0-8.3 s at 500 Hz, both ends included.
        return 1651

    def get_data_path(self, subject: int) -> Path:
        return (
            Path(self.data_path) / 'derivatives' / 'preprocessed_pkl' / f'sub-{subject:02d}' / 'eeg'
        )

    def _load_subject(self, subject_id: int, channel_indices: Optional[List[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Trials of the selected classes, with the pkl rows channel_indices (default: those of
        channel_names)."""
        channel_indices = self._channel_indices if channel_indices is None else channel_indices
        eeg_dir = self.get_data_path(subject_id)

        if not eeg_dir.exists():
            raise FileNotFoundError(f'Subject directory not found: {eeg_dir}')

        pkl_files = sorted(eeg_dir.glob(f'*task-{self.task}*'))
        if not pkl_files:
            raise FileNotFoundError(f'No pkl files for task={self.task} in {eeg_dir}')

        all_X, all_y = [], []

        for pkl_path in pkl_files:
            with open(pkl_path, 'rb') as f:
                trials = pickle.load(f)

            for trial in trials:
                text = trial['text']
                category_idx: Optional[int] = self._textmaps.get(text)
                if category_idx is None:
                    continue

                category_str = self._idx_to_class.get(str(category_idx))
                if category_str not in self._valid_classes:
                    continue

                eeg: np.ndarray = trial['input_features']  # (1, 125, 1651)
                eeg = eeg.squeeze(0)                        # (125, 1651)
                eeg = eeg[channel_indices]
                all_X.append(eeg.astype(np.float32))
                all_y.append(category_str)

        if not all_X:
            raise RuntimeError(f'No trials loaded for subject {subject_id}')

        return np.stack(all_X), np.array(all_y)

    def _subject_recordings(self, subject_id: int) -> List[Recording]:
        self._read_label_maps()
        channels = list(self.CHANNELS['eeg'])
        X, y = self._load_subject(subject_id, list(range(len(channels))))
        return self._trial_recordings(X, y, subject_id, channels, unit='V')

    def load(self) -> None:
        self._read_label_maps()
        all_X, all_y, all_subjects = [], [], []

        for subject_id in self.subjects:
            try:
                X, y = self._load_subject(subject_id)
                all_X.append(X)
                all_y.append(y)
                all_subjects.extend([subject_id] * len(X))
                print(f'  sub-{subject_id:02d}: {X.shape}, categories: {len(np.unique(y))}')
            except Exception as e:
                print(f'  Warning: sub-{subject_id:02d} failed - {e}')

        if not all_X:
            raise RuntimeError('No data loaded.')

        self.X = np.concatenate(all_X, axis=0)
        self.y = np.concatenate(all_y, axis=0)
        self._subjects_per_trial = np.array(all_subjects)

if __name__ == '__main__':
    dataset = Chisco(subjects=[1], task='imagine')
    X, y = dataset.get_data()
    print(f'X: {X.shape}')
    print(f'y unique: {np.unique(y)}')
    print(f'specs: {dataset.specs}')
