# src/datasets/motor_imagery/bnci2003_004.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import BNCI2003_004

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class BNCI2003004(BaseMoabbMiDataset):
    """
    Dataset: BNCI 2003-004 (BCI Competition III, data set IVa).
    118 EEG channels, 5 subjects, 1 session, classes: right_hand / feet.
    Source: https://doi.org/10.1109/TBME.2004.827088
    Loaded via MOABB (BNCI2003_004), 100 Hz version of the competition data.

    Stimulus protocol:
        t=0    cue onset / MI start
        t=3.5  MI end / trial end (then 1.75-2.25s relax)
    Default window: tmin=0.0, tmax=3.5 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 3.5] may fail or return unexpected data.

    Note: only the labelled training part of the competition data is loaded
    (the test cues carry no label), so the trials per subject are very
    unbalanced: aa 168, al 224, av 84, aw 56, ay 28 (280 cues each in total).
    Note: amplitudes are rescaled by 0.1 in load() to undo a MOABB unit bug
    (see load()).
    """

    MI_WINDOW = (0.0, 3.5)
    FULL_WINDOW = (0.0, 3.5)  # not verified beyond MOABB's default interval
    SESSIONS = ('0train',)

    SUBJECTS     = tuple(range(1, 6))
    NATIVE_SFREQ = 100.0
    TASK_DURATION = 3.5
    CHANNELS     = {
        'eeg': (
            'Fp1', 'AFp1', 'Fpz', 'AFp2', 'Fp2', 'AF7', 'AF3', 'AF4', 'AF8', 'FAF5', 'FAF1',
            'FAF2', 'FAF6', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FFC7', 'FFC5',
            'FFC3', 'FFC1', 'FFC2', 'FFC4', 'FFC6', 'FFC8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1',
            'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'CFC7', 'CFC5', 'CFC3', 'CFC1', 'CFC2',
            'CFC4', 'CFC6', 'CFC8', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8', 'CCP7',
            'CCP5', 'CCP3', 'CCP1', 'CCP2', 'CCP4', 'CCP6', 'CCP8', 'TP9', 'TP7', 'CP5', 'CP3',
            'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'PCP7', 'PCP5', 'PCP3', 'PCP1',
            'PCP2', 'PCP4', 'PCP6', 'PCP8', 'P9', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6',
            'P8', 'P10', 'PPO7', 'PPO5', 'PPO1', 'PPO2', 'PPO6', 'PPO8', 'PO7', 'PO3', 'PO1',
            'POz', 'PO2', 'PO4', 'PO8', 'OPO1', 'OPO2', 'O1', 'Oz', 'O2', 'OI1', 'OI2', 'I1', 'I2',
        ),
    }
    CLASSES      = ('right_hand', 'feet')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0train']] = ('0train',),
        classes: Sequence[Literal['right_hand', 'feet']] = ('right_hand', 'feet'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 3.5,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 100.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=BNCI2003_004(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 3.5,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

    def load(self) -> None:
        super().load()
        # The competition stores 'cnt' as int16 in 0.1 uV units ("cnt = 0.1*double(cnt)" in its
        # description), but MOABB 1.5 converts it as if it were uV, so every value is 10x too
        # large: the 8-32 Hz per-trial std came out at ~51 uV against 3-5 uV in the other
        # datasets.
        self.X *= 0.1

    def get_raw(self, subjects=None):
        return [rec.with_data(rec.data * 0.1) for rec in super().get_raw(subjects)]

if __name__ == '__main__':
    dataset = BNCI2003004()
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
