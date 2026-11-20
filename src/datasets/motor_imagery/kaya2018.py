# src/datasets/motor_imagery/kaya2018.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Kaya2018 as MOABBKaya2018

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Kaya2018(BaseMoabbMiDataset):
    """
    Dataset: Kaya 2018 (large MI/ME EEG database, CLA paradigm).
    19 EEG channels, 7 subjects (via the CLA sub-dataset MOABB exposes as
    left_hand/right_hand/passive), 1 session, classes: left_hand / right_hand.
    Source: https://doi.org/10.1038/sdata.2018.211
    Loaded via MOABB (Kaya2018).

    Stimulus protocol:
        t=0  cue onset / MI start
        t=1  MI end / trial end
    Default window: tmin=0.0, tmax=1.0 (MOABB's official MI interval - short,
    this protocol uses brief 1s cues).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 1.0] may fail or return unexpected data.
    Note: 'passive' (a rest/no-imagery class) is also available natively.
    """

    MI_WINDOW = (0.0, 1.0)
    FULL_WINDOW = (0.0, 1.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 8))
    NATIVE_SFREQ = 200.0
    TASK_DURATION = 1.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4',
            'T5', 'T6', 'Fz', 'Cz', 'Pz',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand', 'passive')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand', 'passive']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 1.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 200.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBKaya2018(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 1.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Kaya2018(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
