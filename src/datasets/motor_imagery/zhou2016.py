# src/datasets/motor_imagery/zhou2016.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Zhou2016

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Zhou2016MI(BaseMoabbMiDataset):
    """
    Dataset: Zhou 2016.
    14 EEG channels, 4 subjects, 3 sessions, classes: left_hand / right_hand / feet.
    Source: https://doi.org/10.1371/journal.pone.0162657
    Loaded via MOABB (Zhou2016).

    Stimulus protocol:
        t=0  cue onset (1s beep + 5s arrow)
        t=5  MI end
    Default window: tmin=0.0, tmax=5.0 (MI window).
    Pass tmin=None, tmax=None for full trial.
    """

    # Windows ref: https://journals.plos.org/plosone/article/figure/image?size=large&id=10.1371/journal.pone.0162657.g001

    MI_WINDOW = (0.0, 5.0)
    FULL_WINDOW = (-1.0, 5.0)
    SESSIONS = ('0', '1', '2')

    SUBJECTS     = (1, 2, 3, 4)
    NATIVE_SFREQ = 250.0
    TASK_DURATION = 5.0
    CHANNELS     = {
        'eeg': ('Fp1', 'Fp2', 'FC3', 'FCz', 'FC4', 'C3', 'Cz', 'C4', 'CP3', 'CPz', 'CP4', 'O1', 'Oz', 'O2'),
    }
    CLASSES      = ('left_hand', 'right_hand', 'feet')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2']] = ('0', '1', '2'),
        classes: Sequence[Literal['left_hand', 'right_hand', 'feet']] = ('left_hand', 'right_hand', 'feet'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 5.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=Zhou2016(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -1.0,
            tmax=tmax if tmax is not None else 5.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Zhou2016MI()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
