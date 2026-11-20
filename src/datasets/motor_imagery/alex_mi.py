# src/datasets/motor_imagery/alex_mi.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import AlexMI

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class AlexMotorImagery(BaseMoabbMiDataset):
    """
    Dataset: AlexMI (Barachant 2012).
    16 EEG channels, 8 subjects, 1 session, classes: right_hand / feet / rest.
    Source: PhD dissertation of A. Barachant.
    Loaded via MOABB (AlexMI).

    Stimulus protocol:
        t=0  MI onset
        t=3  MI end
    Default window: tmin=0.0, tmax=3.0 (MI window).
    Pass tmin=None, tmax=None for full trial.
    """

    MI_WINDOW = (0.0, 3.0)
    FULL_WINDOW = (-1.0, 3.0)
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 9))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 3.0
    CHANNELS     = {
        'eeg': (
            'Fpz', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8', 'P7', 'P3', 'Pz',
            'P4', 'P8',
        ),
    }
    CLASSES      = ('right_hand', 'feet', 'rest')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['right_hand', 'feet', 'rest']] = ('right_hand', 'feet'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 3.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=AlexMI(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -1.0,
            tmax=tmax if tmax is not None else 3.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = AlexMotorImagery()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
