from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Stieger2021 as MOABBStieger2021

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Stieger2021(BaseMoabbMiDataset):
    """
    Dataset: Stieger 2021.
    60 EEG channels, 62 subjects, classes: left hand / right hand / both hands / rest.
    Source: https://figshare.com/articles/dataset/Human_EEG_Dataset_for_Brain-Computer_Interface_and_Meditation/13123148
    Loaded via MOABB (Stieger2021).

    Stimulus protocol:
        t=0  target presentation / MI start (after MOABB shift)
        t=3  trial end (variable; feedback up to 6s but MOABB crops at 3s)
    Default window: tmin=0.0, tmax=3.0 (MI window).
    Pass tmin=None, tmax=None for full trial.

    Note: 41 subjects have 11 sessions, 21 have only sessions 1-7 (SEVEN_SESSION_SUBJECTS).
    Note: MOABB interpolates bad channels automatically per session.
    Note: 62 subjects split into 33 MBSR and 29 waitlist control groups.
    """

    MI_WINDOW = (0.0, 3.0)
    FULL_WINDOW = (-2.0, 3.0)
    SESSIONS = ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11')

    # Subjects recorded in sessions 1-7 only; the other 41 have all 11
    # (figshare article 13123148 file listing: 598 files = 41 x 11 + 21 x 7).
    SEVEN_SESSION_SUBJECTS = (3, 5, 6, 20, 21, 22, 23, 37, 39, 40, 42, 43, 45, 48, 49, 52, 56, 57, 60, 61, 62)

    SUBJECTS     = tuple(range(1, 63))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = None  # closed-loop trials end when the cursor reaches a target
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6',
            'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3',
            'C1', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4',
            'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5',
            'PO3', 'POz', 'PO4', 'PO6', 'PO8', 'O1', 'Oz', 'O2',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand', 'both_hand', 'rest')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11']] = ('1',),
        classes: Sequence[Literal['left_hand', 'right_hand', 'both_hand', 'rest']] = ('left_hand', 'right_hand', 'both_hand', 'rest'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 3.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        if not set(sessions) & set(self.SESSIONS[:7]):
            # MOABB returns no data for a subject that lacks every requested session
            absent = sorted(set(subjects) & set(self.SEVEN_SESSION_SUBJECTS))
            if absent:
                raise ValueError(
                    f'Stieger2021: subjects {absent} only have sessions 1-7, '
                    f'so they have no recordings for sessions {list(sessions)}.'
                )
        super().__init__(
            moabb_dataset=MOABBStieger2021(sessions=[int(s) for s in sessions]),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -2.0,
            tmax=tmax if tmax is not None else 3.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Stieger2021(subjects=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], sessions=['1'])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
