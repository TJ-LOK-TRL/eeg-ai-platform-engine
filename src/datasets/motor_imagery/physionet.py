from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import PhysionetMI as MOABBPhysionetMI

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class PhysionetMI(BaseMoabbMiDataset):
    """
    Dataset: PhysioNet Motor Imagery (EEGMMIDB).
    64 EEG channels, 109 subjects, classes: left hand / right hand / feet / hands.
    Source: https://physionet.org/content/eegmmidb/1.0.0
    Loaded via MOABB (PhysionetMI).

    Stimulus protocol:
        t=0  cue onset / MI start (after MOABB shift)
        t=3  MI end / trial end
    Default window: tmin=0.0, tmax=3.0 (MI window).
    Pass tmin=None, tmax=None for full trial.

    Note: subjects 88, 92 and 100 were recorded at 128 Hz instead of 160 Hz.
    get_data() filters each recording at its own rate and resamples the trials
    to `resample` (160 by default), so every subject comes out alike. get_raw()
    returns those three at 128 Hz: resample them before any processing built
    for one sampling rate.
    Note: only 1 session per subject; 6 MI runs exposed by MOABB
    (runs 4,6,8,10,12,14 from the full 14-run protocol).
    """

    MI_WINDOW = (0.0, 3.0)
    FULL_WINDOW = (0.0, 3.0)  # no pre-cue baseline available via MOABB
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 110))
    NATIVE_SFREQ = 160.0
    TASK_DURATION = 3.0
    CHANNELS     = {
        'eeg': (
            'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4',
            'C6', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'Fp1', 'Fpz', 'Fp2', 'AF7',
            'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
            'FT7', 'FT8', 'T7', 'T8', 'T9', 'T10', 'TP7', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz',
            'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2', 'Iz',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand', 'feet', 'hands', 'rest')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand', 'feet', 'hands', 'rest']] = ('left_hand', 'right_hand', 'feet', 'hands', 'rest'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 3.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 160.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBPhysionetMI(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 3.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = PhysionetMI(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
