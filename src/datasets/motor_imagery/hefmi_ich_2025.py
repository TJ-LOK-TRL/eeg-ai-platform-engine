# src/datasets/motor_imagery/hefmi_ich_2025.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import HefmiIch2025 as MOABBHefmiIch2025

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class HefmiIch2025(BaseMoabbMiDataset):
    """
    Dataset: Hefmi-ICH 2025 (hybrid EEG-fNIRS MI, intracerebral hemorrhage).
    32 EEG channels, 37 subjects, 3 sessions, classes: left_hand / right_hand.
    Source: https://doi.org/10.1038/s41597-025-06100-7
    Loaded via MOABB (HefmiIch2025).

    IMPORTANT: this is a MIXED clinical population, NOT healthy volunteers
    like the other datasets in this framework - 17 healthy + 20
    intracerebral hemorrhage (ICH) patients. MI signal quality/strength may
    differ substantially from healthy-population datasets. Treat results
    from this dataset as a distinct category (clinical transfer), not a
    like-for-like comparison with the rest.

    Stimulus protocol:
        t=0  cue onset / MI start
        t=10  MI end / trial end
    Default window: tmin=0.0, tmax=10.0 (MOABB's official MI interval, long
    trials - 27s total trial length per the source paper).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 10.0] may fail or return unexpected data.
    """

    MI_WINDOW = (0.0, 10.0)
    FULL_WINDOW = (0.0, 10.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0', '1', '2')

    SUBJECTS     = tuple(range(1, 38))
    NATIVE_SFREQ = 256.0
    TASK_DURATION = 10.0
    CHANNELS     = {
        'eeg': (
            'FC1', 'AF3', 'AF4', 'CP1', 'CP2', 'CP6', 'Cz', 'C3', 'C4', 'T7', 'T8', 'FC2', 'FC5',
            'FC6', 'Pz', 'CP5', 'PO3', 'PO4', 'Oz', 'Fp2', 'Fp1', 'Fz', 'F3', 'F4', 'F7', 'F8',
            'P3', 'P4', 'P7', 'P8', 'O1', 'O2',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2']] = ('0', '1', '2'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 10.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 256.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBHefmiIch2025(),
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
    dataset = HefmiIch2025(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
