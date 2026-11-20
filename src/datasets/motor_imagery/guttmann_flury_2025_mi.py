# src/datasets/motor_imagery/guttmann_flury_2025_mi.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import GuttmannFlury2025_MI as MOABBGuttmannFlury2025MI

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class GuttmannFlury2025MI(BaseMoabbMiDataset):
    """
    Dataset: Guttmann-Flury 2025 (Eye-BCI multimodal MI/ME).
    62 EEG channels, 31 subjects, 3 sessions, classes: left_hand / right_hand.
    Source: https://doi.org/10.1038/s41597-025-04861-9
    Loaded via MOABB (GuttmannFlury2025_MI).
    Note: MOABB also exposes GuttmannFlury2025_ME (motor EXECUTION, not
    imagery) from the same subjects - not wrapped here, this class is the
    imagery-only variant.

    Stimulus protocol:
        t=0  cue onset / MI start
        t=4  MI end / trial end
    Default window: tmin=0.0, tmax=4.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 4.0] may fail or return unexpected data.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (0.0, 4.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0', '1', '2')

    SUBJECTS     = tuple(range(1, 32))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6',
            'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3',
            'C1', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4',
            'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5',
            'PO3', 'POz', 'PO4', 'PO6', 'PO8', 'O1', 'Oz', 'O2', 'CB1', 'CB2', 'M1', 'M2',
        ),
        'eog': ('HEO',),
        'misc': ('Trig',),   # the trigger, stored as an EEG channel
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2']] = ('0', '1', '2'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg', 'eog']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBGuttmannFlury2025MI(),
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
    dataset = GuttmannFlury2025MI(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
