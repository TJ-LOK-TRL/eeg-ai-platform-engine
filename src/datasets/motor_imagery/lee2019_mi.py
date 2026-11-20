from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Lee2019_MI as MOABBLee2019MI

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Lee2019MI(BaseMoabbMiDataset):
    """
    Dataset: Lee 2019 Motor Imagery.
    62 EEG channels + 4 EMG, 54 subjects, classes: left hand / right hand.
    Source: http://openbmi.org
    Loaded via MOABB (Lee2019_MI).

    Stimulus protocol:
        t=0  cue onset / MI start (after MOABB shift)
        t=4  MI end / trial end
    Default window: tmin=0.0, tmax=4.0 (MI window).
    Pass tmin=None, tmax=None for full trial.

    Note: MOABB loads only the train phase by default (200 trials/session).
    Test phase labels are not provided for MI and cannot be used for classification.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (-3.0, 4.0)
    SESSIONS = ('0', '1')

    SUBJECTS     = tuple(range(1, 55))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3',
            'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10', 'P7', 'P3', 'Pz', 'P4',
            'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'FC3', 'FC4', 'C5', 'C1', 'C2', 'C6', 'CP3',
            'CPz', 'CP4', 'P1', 'P2', 'POz', 'FT9', 'FTT9h', 'TTP7h', 'TP7', 'TPP9h', 'FT10',
            'FTT10h', 'TPP8h', 'TP8', 'TPP10h', 'F9', 'F10', 'AF7', 'AF3', 'AF4', 'AF8', 'PO3',
            'PO4',
        ),
        'emg': ('EMG1', 'EMG2', 'EMG3', 'EMG4'),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1']] = ('0', '1'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg', 'emg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        moabb_dataset = MOABBLee2019MI()
        # MOABB 1.5 selects Lee2019 sessions with 1-based ids ([1, 2]) but names them
        # 0-based ('0', '1'), so its own session filter silently kept only the second
        # session (100 of the 200 trials per subject). Select the names it generates.
        moabb_dataset._selected_sessions = [0, 1]
        super().__init__(
            moabb_dataset=moabb_dataset,
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -3.0,
            tmax=tmax if tmax is not None else 4.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Lee2019MI(subjects=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
