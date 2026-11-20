# src/datasets/motor_imagery/forenzo2023.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Forenzo2023 as MOABBForenzo2023

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Forenzo2023(BaseMoabbMiDataset):
    """
    Dataset: Forenzo 2023 (motor imagery + spatial attention).
    64 EEG channels, 25 subjects, 5 sessions, classes: left_hand / right_hand.
    Source: https://doi.org/10.1109/TBME.2023.3298957
    Loaded via MOABB (Forenzo2023).

    Note: this dataset's raw channel names are UPPERCASE (e.g. 'CZ', 'FP1'),
    unlike most other datasets in this framework which use title case
    ('Cz', 'Fp1') - pass channels=['C3', 'CZ', 'C4'] (uppercase), not the
    title-case spelling used elsewhere, when selecting a channel subset.

    Stimulus protocol:
        t=0  cue onset / MI start
        t=4  MI end / trial end
    Default window: tmin=0.0, tmax=4.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 4.0] may fail or return unexpected data.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (0.0, 4.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0', '1', '2', '3', '4')

    SUBJECTS     = tuple(range(1, 26))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6',
            'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3',
            'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'M1', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2',
            'CP4', 'CP6', 'TP8', 'M2', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7',
            'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ', 'O2', 'CB2',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2', '3', '4']] = ('0', '1', '2', '3', '4'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        moabb_dataset = MOABBForenzo2023()
        # MOABB maps target code 1 -> left_hand, 2 -> right_hand, but the recordings
        # follow the opposite convention (1 = right, 2 = left), the one MOABB itself uses
        # for Stieger2021 (same lab, same BCI2000 setup). Evidence: the mu-band (8-13 Hz)
        # lateralisation (C4 - C3 log-variance, left minus right trials) has the
        # physiological negative sign in 79-100% of the subjects of 9 other left/right
        # datasets but the positive sign in 72% of the Forenzo2023 subjects, and
        # cross-dataset zero-shot decoding of Forenzo2023 fell below chance (41%).
        moabb_dataset.event_id = {'left_hand': 2, 'right_hand': 1}
        super().__init__(
            moabb_dataset=moabb_dataset,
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
    dataset = Forenzo2023(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
