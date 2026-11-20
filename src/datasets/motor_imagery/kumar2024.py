# src/datasets/motor_imagery/kumar2024.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets.kumar2024 import Kumar2024

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Kumar2024MI(BaseMoabbMiDataset):
    """
    Dataset: Kumar 2024.
    22 EEG + 3 EOG channels, 18 subjects, 6 sessions,
    classes: left_hand / right_hand.
    Source: https://doi.org/10.1093/pnasnexus/pgae076
    Loaded via MOABB (Kumar2024).

    Stimulus protocol (bar-feedback task):
        t=0   fixation cross (1s)
        t=1   cue presentation (1.5s)
        t=2.5 MI + visual feedback (up to 5s offline / 7s online)
    MOABB interval=[0, 5] aligned to cue onset.

    Sessions:
        '0' — offline calibration (4 runs x 20 trials = 80 trials/subject)
        '1' — online session 1   (4 runs x 20 trials = 80 trials/subject)
        '2' — online session 2   (3 runs x 20 trials = 60 trials/subject)
        '3' — online session 3   (3 runs x 20 trials = 60 trials/subject)
        '4' — online session 4   (3 runs x 20 trials = 60 trials/subject)
        '5' — online session 5   (3 runs x 20 trials = 60 trials/subject)

    Default window: tmin=0.0, tmax=5.0 (MI window).
    Pass tmin=None, tmax=None for pre-cue baseline included (-2 to 5).
    """

    # Windows ref in method section: https://academic.oup.com/pnasnexus/article/3/2/pgae076/7609232?login=false#446076720
    MI_WINDOW = (0.0, 5.0)
    FULL_WINDOW = (-2.0, 5.0)
    
    SESSIONS = ('0', '1', '2', '3', '4', '5')

    SUBJECTS     = tuple(range(1, 19))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 5.0
    CHANNELS     = {
        'eeg': (
            'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'C3', 'Cz', 'C4', 'CP5',
            'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8', 'POz',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2', '3', '4', '5']] = ('0', '1', '2', '3', '4', '5'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 5.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=Kumar2024(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -2.0,
            tmax=tmax if tmax is not None else 5.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Kumar2024MI()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
