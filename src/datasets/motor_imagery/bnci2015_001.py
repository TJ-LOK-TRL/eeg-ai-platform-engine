from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import BNCI2015_001

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class BNCI2015001(BaseMoabbMiDataset):
    """
    Dataset: BNCI Horizon 2015-001.
    13 EEG channels, 12 subjects, classes: right hand / feet.
    Source: http://bnci-horizon-2020.eu/database/data-sets
    Loaded via MOABB (BNCI2015_001).

    Stimulus protocol:
        t=0  cue onset (after MOABB shift)
        t=5  MI end / trial end
    Default window: tmin=0.0, tmax=5.0 (MI window).
    Pass tmin=None, tmax=None for full trial.

    Note: most subjects have 2 sessions (A, B); some have a 3rd (not exposed by MOABB).
    """

    MI_WINDOW = (0.0, 5.0)
    FULL_WINDOW = (-3.0, 5.0)
    SESSIONS = ('0A', '1B')

    SUBJECTS     = tuple(range(1, 13))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 5.0
    CHANNELS     = {
        'eeg': ('FC3', 'FCz', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'CP3', 'CPz', 'CP4'),
    }
    CLASSES      = ('right_hand', 'feet')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0A', '1B']] = ('0A', '1B'),
        classes: Sequence[Literal['right_hand', 'feet']] = ('right_hand', 'feet'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 5.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 512.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=BNCI2015_001(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -3.0,
            tmax=tmax if tmax is not None else 5.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = BNCI2015001()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
