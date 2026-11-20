# src/datasets/motor_imagery/dreyer2023.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Dreyer2023 as MOABBDreyer2023

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Dreyer2023(BaseMoabbMiDataset):
    """
    Dataset: Dreyer 2023 (large BCI-naive user database with profile info).
    27 EEG channels, 87 subjects, 1 session, classes: left_hand / right_hand.
    Source: Pillette, Roc, N'kaoua & Lotte (2021), Int. J. Human-Computer
    Studies, 149, 102603. Loaded via MOABB (Dreyer2023).
    Note: MOABB also exposes Dreyer2023A/B/C as sub-cohorts of the same
    study (split by user profile/expertise group) - this class loads the
    full pooled dataset.

    Stimulus protocol:
        t=0  cue onset / MI start
        t=5  MI end / trial end
    Default window: tmin=0.0, tmax=5.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 5.0] may fail or return unexpected data.
    """

    MI_WINDOW = (0.0, 5.0)
    FULL_WINDOW = (0.0, 5.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 88))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 5.0
    CHANNELS     = {
        'eeg': (
            'Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'C1', 'C3', 'C5', 'C2', 'C4', 'C6', 'F4', 'FC2', 'FC4',
            'FC6', 'CP2', 'CP4', 'CP6', 'P4', 'F3', 'FC1', 'FC3', 'FC5', 'CP1', 'CP3', 'CP5', 'P3',
        ),
        'eog': ('EOG1', 'EOG2', 'EOG3'),
        'emg': ('EMGg', 'EMGd'),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 5.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 512.0,
        channel_types: Optional[Sequence[Literal['eeg', 'eog', 'emg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBDreyer2023(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 5.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Dreyer2023(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
