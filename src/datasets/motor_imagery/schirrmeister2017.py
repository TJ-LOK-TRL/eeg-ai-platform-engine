# src/datasets/motor_imagery/schirrmeister2017.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Schirrmeister2017 as MOABBSchirrmeister2017

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Schirrmeister2017(BaseMoabbMiDataset):
    """
    Dataset: Schirrmeister 2017 (High Gamma Dataset).
    128 EEG channels + 2 EOG + 3 EMG, 14 subjects, classes: left hand / right hand / feet / rest.
    Source: https://github.com/robintibor/high-gamma-dataset
    Loaded via MOABB (Schirrmeister2017).

    Stimulus protocol:
        t=0  cue onset / movement start (after MOABB shift)
        t=4  trial end
    Default window: tmin=0.0, tmax=4.0 (full movement window).
    Pass tmin=None, tmax=None for full trial.

    Note: dataset contains real executed movements, not motor imagery.
    Note: original sfreq=500 Hz; paper resampled to 250 Hz for experiments.
    Note: MOABB exposes only 1 session (train+test merged); train ~880 trials, test ~160 trials.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (0.0, 4.0)  # no pre-cue baseline available via MOABB
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 15))
    NATIVE_SFREQ = 500.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fp2', 'Fpz', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'M1',
            'T7', 'C3', 'Cz', 'C4', 'T8', 'M2', 'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4',
            'P8', 'POz', 'O1', 'Oz', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F5', 'F1', 'F2', 'F6',
            'FC3', 'FCz', 'FC4', 'C5', 'C1', 'C2', 'C6', 'CP3', 'CPz', 'CP4', 'P5', 'P1', 'P2',
            'P6', 'PO5', 'PO3', 'PO4', 'PO6', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'FT9',
            'FT10', 'TPP9h', 'TPP10h', 'PO9', 'PO10', 'P9', 'P10', 'AFF1', 'AFz', 'AFF2', 'FFC5h',
            'FFC3h', 'FFC4h', 'FFC6h', 'FCC5h', 'FCC3h', 'FCC4h', 'FCC6h', 'CCP5h', 'CCP3h',
            'CCP4h', 'CCP6h', 'CPP5h', 'CPP3h', 'CPP4h', 'CPP6h', 'PPO1', 'PPO2', 'I1', 'Iz', 'I2',
            'AFp3h', 'AFp4h', 'AFF5h', 'AFF6h', 'FFT7h', 'FFC1h', 'FFC2h', 'FFT8h', 'FTT9h',
            'FTT7h', 'FCC1h', 'FCC2h', 'FTT8h', 'FTT10h', 'TTP7h', 'CCP1h', 'CCP2h', 'TTP8h',
            'TPP7h', 'CPP1h', 'CPP2h', 'TPP8h', 'PPO9h', 'PPO5h', 'PPO6h', 'PPO10h', 'POO9h',
            'POO3h', 'POO4h', 'POO10h', 'OI1h', 'OI2h',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand', 'feet', 'rest')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand', 'feet', 'rest']] = ('left_hand', 'right_hand', 'feet', 'rest'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 500.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBSchirrmeister2017(),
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
    dataset = Schirrmeister2017(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
