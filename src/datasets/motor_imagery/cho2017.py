from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Cho2017 as MOABBCho2017

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Cho2017(BaseMoabbMiDataset):
    """
    Dataset: Cho 2017 (GigaDB Motor Imagery).
    64 EEG channels + 4 EMG, 52 subjects, classes: left hand / right hand.
    Source: https://gigadb.org/dataset/100295
    Loaded via MOABB (Cho2017).

    Stimulus protocol:
        t=0  instruction onset / MI start (after MOABB shift)
        t=3  MI end / trial end
    Default window: tmin=0.0, tmax=3.0 (MI window).
    Pass tmin=None, tmax=None for full trial.

    Note: only 1 session per subject. Trial count varies (100 or 120 per class).
    """

    MI_WINDOW = (0.0, 3.0)
    FULL_WINDOW = (-2.0, 3.0)
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 53))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 3.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'AF7', 'AF3', 'F1', 'F3', 'F5', 'F7', 'FT7', 'FC5', 'FC3', 'FC1', 'C1', 'C3',
            'C5', 'T7', 'TP7', 'CP5', 'CP3', 'CP1', 'P1', 'P3', 'P5', 'P7', 'P9', 'PO7', 'PO3',
            'O1', 'Iz', 'Oz', 'POz', 'Pz', 'CPz', 'Fpz', 'Fp2', 'AF8', 'AF4', 'AFz', 'Fz', 'F2',
            'F4', 'F6', 'F8', 'FT8', 'FC6', 'FC4', 'FC2', 'FCz', 'Cz', 'C2', 'C4', 'C6', 'T8',
            'TP8', 'CP6', 'CP4', 'CP2', 'P2', 'P4', 'P6', 'P8', 'P10', 'PO8', 'PO4', 'O2',
        ),
        'emg': ('EMG1', 'EMG2', 'EMG3', 'EMG4'),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 3.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 512.0,
        channel_types: Optional[Sequence[Literal['eeg', 'emg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBCho2017(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -2.0,
            tmax=tmax if tmax is not None else 3.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Cho2017(subjects=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
