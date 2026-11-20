# src/datasets/motor_imagery/brandl2020.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Brandl2020 as MOABBBrandl2020

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Brandl2020(BaseMoabbMiDataset):
    """
    Dataset: Brandl 2020 (Motor Imagery under distraction).
    63 EEG channels, 16 subjects, 1 session, classes: left_hand / right_hand.
    Source: https://doi.org/10.3389/fnins.2020.566147
    Loaded via MOABB (Brandl2020).

    Stimulus protocol:
        t=0  cue onset / MI start
        t=4.5  MI end / trial end
    Default window: tmin=0.0, tmax=4.5 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 4.5] may fail or return unexpected data.
    """

    MI_WINDOW = (0.0, 4.5)
    FULL_WINDOW = (0.0, 4.5)  # not verified beyond MOABB's default interval
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 17))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 4.5
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fp2', 'AF3', 'AF4', 'F9', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F10',
            'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'CFC7', 'CFC5', 'CFC3', 'CFC1',
            'CFC2', 'CFC4', 'CFC6', 'CFC8', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
            'CCP7', 'CCP5', 'CCP3', 'CCP1', 'CCP2', 'CCP4', 'CCP6', 'CCP8', 'CP5', 'CP3', 'CP1',
            'CPz', 'CP2', 'CP4', 'CP6', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'PO3', 'PO4',
            'O1', 'O2',
        ),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.5,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBBrandl2020(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 4.5,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Brandl2020(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
