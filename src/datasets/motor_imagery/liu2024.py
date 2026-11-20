# src/datasets/motor_imagery/liu2024.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Liu2024 as MOABBLiu2024

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Liu2024(BaseMoabbMiDataset):
    """
    Dataset: Liu 2024 (acute stroke motor imagery).
    29 EEG channels, 50 subjects, 1 session, classes: left_hand / right_hand.
    Source: https://doi.org/10.1038/s41597-023-02787-8
    Loaded via MOABB (Liu2024).

    IMPORTANT: this is a CLINICAL population, NOT healthy volunteers like
    most other datasets in this framework - acute stroke patients, 1-30
    days post-stroke. MI signal quality/strength may differ substantially
    from healthy-population datasets. Treat results from this dataset as a
    distinct category (clinical transfer), not a like-for-like comparison
    with the rest.

    Stimulus protocol:
        t=0  cue onset / MI start
        t=4  MI end / trial end
    Default window: tmin=0.0, tmax=4.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 4.0] may fail or return unexpected data.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (0.0, 4.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 51))
    NATIVE_SFREQ = 500.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'FP1', 'FP2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FCz', 'FC3', 'FC4', 'FT7', 'FT8', 'Cz',
            'C3', 'C4', 'T3', 'T4', 'CP3', 'CP4', 'TP7', 'TP8', 'Pz', 'P3', 'P4', 'T5', 'T6', 'Oz',
            'O1', 'O2',
        ),
        'eog': ('HEOL', 'VEOR'),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 500.0,
        channel_types: Optional[Sequence[Literal['eeg', 'eog']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBLiu2024(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 4.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Liu2024(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
