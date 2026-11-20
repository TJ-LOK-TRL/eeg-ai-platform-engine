# src/datasets/motor_imagery/shin2017a.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Shin2017A as MOABBShin2017A

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Shin2017A(BaseMoabbMiDataset):
    """
    Dataset: Shin 2017 A (hybrid EEG-NIRS, motor imagery part).
    30 EEG channels + 2 EOG, 29 subjects, 3 sessions, classes: left_hand / right_hand.
    Source: https://doi.org/10.1109/TNSRE.2016.2628057
    Loaded via MOABB (Shin2017A), EEG only (the NIRS recordings are not used).
    The distributed EEG is already downsampled to 200 Hz.

    Stimulus protocol:
        t=-2  instruction (arrow) onset
        t=0   task onset / MI start (MOABB's marker is the task, not the cue)
        t=10  MI end, then 15-17s rest
    Default window: tmin=0.0, tmax=10.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 10.0] may fail or return unexpected data.

    Sessions: '0imagery', '2imagery', '4imagery' are the three MI sessions
    (the odd ones are mental arithmetic, not loaded), 20 trials each
    (10 per class), 60 trials per subject.
    Note: the licence must be accepted to download this dataset (done here
    with accept=True).
    """

    MI_WINDOW = (0.0, 10.0)
    FULL_WINDOW = (0.0, 10.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0imagery', '2imagery', '4imagery')

    SUBJECTS     = tuple(range(1, 30))
    NATIVE_SFREQ = 200.0
    TASK_DURATION = 10.0
    CHANNELS     = {
        'eeg': (
            'F7', 'AFF5h', 'F3', 'AFp1', 'AFp2', 'AFF6h', 'F4', 'F8', 'AFF1h', 'AFF2h', 'Cz', 'Pz',
            'FCC5h', 'FCC3h', 'CCP5h', 'CCP3h', 'T7', 'P7', 'P3', 'PPO1h', 'POO1', 'POO2', 'PPO2h',
            'P4', 'FCC4h', 'FCC6h', 'CCP4h', 'CCP6h', 'P8', 'T8',
        ),
        'eog': ('VEOG', 'HEOG'),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0imagery', '2imagery', '4imagery']] = ('0imagery', '2imagery', '4imagery'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 10.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 200.0,
        channel_types: Optional[Sequence[Literal['eeg', 'eog']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBShin2017A(accept=True),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 10.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Shin2017A(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
