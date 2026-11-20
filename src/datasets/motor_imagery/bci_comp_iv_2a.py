import numpy as np
from collections.abc import Sequence
from typing import Literal, Optional
from moabb.datasets import BNCI2014_001

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset 


class BCICompIV2a(BaseMoabbMiDataset):
    """
    Dataset 1: BCI Competition IV Dataset 2a.
    22 channels, 9 subjects, classes: left hand / right hand / tongue / foot.
    Source: https://www.bbci.de/competition/iv/download/index.html
    Loaded via MOABB (BNCI2014_001).
    """

    MI_WINDOW = (0, 4)
    FULL_WINDOW = (-2, 4)
    FULL_WINDOW_WITH_GAP = (-2, 6)
    SESSIONS = ('0train', '1test')

    SUBJECTS     = (1, 2, 3, 4, 5, 6, 7, 8, 9)
    NATIVE_SFREQ = 250.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
            'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'POz',
        ),
        'eog': ('EOG1', 'EOG2', 'EOG3'),
    }
    CLASSES      = ('left_hand', 'right_hand', 'feet', 'tongue')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0train', '1test']] = ('0train',),
        classes: Sequence[Literal['left_hand', 'right_hand', 'tongue', 'feet']] = ('left_hand', 'right_hand', 'tongue', 'feet'),
        tmin: Optional[float] = 0,
        tmax: Optional[float] = 4,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250,
        channel_types: Optional[Sequence[Literal['eeg', 'eog']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=BNCI2014_001(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -2,
            tmax=tmax if tmax is not None else 4,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = BCICompIV2a(channel_types=['eeg', 'eog'])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'y shape: {y.shape}')
    print(f'Classes: {np.unique(y)}')
    
