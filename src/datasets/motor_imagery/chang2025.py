# src/datasets/motor_imagery/chang2025.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Chang2025 as MOABBChang2025

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Chang2025(BaseMoabbMiDataset):
    """
    Dataset: Chang 2025 (multi-paradigm upper limb rehabilitation).
    59 EEG channels, 28 subjects, 4 sessions, classes: left_hand / right_hand / both_hands.
    Source: https://doi.org/10.1038/s41597-025-06147-6
    Loaded via MOABB (Chang2025).

    Stimulus protocol:
        t=0  cue onset / MI start
        t=4  MI end / trial end
    Default window: tmin=0.0, tmax=4.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 4.0] may fail or return unexpected data.
    Note: this class restricts to the 2 left/right classes by default -
    'both_hands' is also available natively (pass classes= to include it).
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (0.0, 4.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0', '1', '2', '3')

    SUBJECTS     = tuple(range(1, 29))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'Fpz', 'Fp1', 'Fp2', 'AF3', 'AF4', 'AF7', 'AF8', 'Fz', 'F1', 'F2', 'F3', 'F4', 'F5',
            'F6', 'F7', 'F8', 'FCz', 'FC1', 'FC2', 'FC3', 'FC4', 'FC5', 'FC6', 'FT7', 'FT8', 'Cz',
            'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'T7', 'T8', 'CP1', 'CP2', 'CP3', 'CP4', 'CP5',
            'CP6', 'TP7', 'TP8', 'Pz', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'POz', 'PO3', 'PO4',
            'PO5', 'PO6', 'PO7', 'PO8', 'Oz', 'O1', 'O2',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand', 'both_hands')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2', '3']] = ('0', '1', '2', '3'),
        classes: Sequence[Literal['left_hand', 'right_hand', 'both_hands']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBChang2025(),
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
    dataset = Chang2025(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
