from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import BNCI2014_004

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class BNCI2014004(BaseMoabbMiDataset):
    """
    Dataset: BNCI 2014-004.
    3 EEG channels (C3, Cz, C4) + 3 EOG, 9 subjects, classes: left hand / right hand.
    Source: http://bnci-horizon-2020.eu/database/data-sets
    Loaded via MOABB (BNCI2014_004).

    Stimulus protocol:
        t=0  cue onset (after MOABB shift)
        t=4.5 MI end
    Default window: tmin=0.0, tmax=4.5 (MI window).
    Pass tmin=None, tmax=None for full trial.
    """

    MI_WINDOW = (0.0, 4.5)
    FULL_WINDOW = (-3.0, 7.5)
    SESSIONS = ('0train', '1train', '2train', '3test', '4test')

    SUBJECTS     = tuple(range(1, 10))
    NATIVE_SFREQ = 250.0
    TASK_DURATION = 4.5
    CHANNELS     = {
        'eeg': ('C3', 'Cz', 'C4'),
        'eog': ('EOG1', 'EOG2', 'EOG3'),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0train', '1train', '2train', '3test', '4test']] = ('0train', '1train', '2train'),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.5,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250.0,
        channel_types: Optional[Sequence[Literal['eeg', 'eog']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=BNCI2014_004(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -3.0,
            tmax=tmax if tmax is not None else 7.5,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = BNCI2014004()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
