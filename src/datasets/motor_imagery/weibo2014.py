# src/datasets/motor_imagery/weibo2014.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Weibo2014 as MOABBWeibo2014

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class Weibo2014(BaseMoabbMiDataset):
    """
    Dataset: Weibo 2014 (simple and compound limb motor imagery).
    60 EEG channels + 2 EOG, 10 subjects, 1 session,
    classes: left_hand / right_hand / hands / feet / left_hand_right_foot /
    right_hand_left_foot / rest.
    Source: https://doi.org/10.1371/journal.pone.0114853
    Loaded via MOABB (Weibo2014). The distributed data are already epoched
    at 200 Hz; MOABB de-means each 8s trial and joins them with zero buffers.

    Note: CB1 / CB2 are typed 'misc' by MOABB and are not part of the EEG set.

    Stimulus protocol (t relative to MOABB's cue-aligned interval start):
        t=-3  trial start (white circle), t=-1 preparation cue (red circle)
        t=0   task text onset / MI start
        t=4   MI end, 'Rest' shown at t=4..5
    MOABB interval=[3, 7] from trial start, i.e. aligned to the task cue.
    Default window: tmin=0.0, tmax=4.0 (MI window).
    Pass tmin=None, tmax=None for the whole trial before MI end (-3 to 4).

    Note: 80 trials per class (8 sections x 10 trials of each MI task plus one
    section of 80 rest trials), 560 trials per subject - except subject 6,
    whose file holds only 7 MI sections (70 per MI class, 500 trials).
    Note: the zips are served by Harvard Dataverse, which answers 403 to the
    default python-requests User-Agent; they were fetched with curl and
    unpacked to MNE-weibo-2014/subject_<N>.mat as MOABB expects.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (-3.0, 4.0)
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 11))
    NATIVE_SFREQ = 200.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6',
            'F8', 'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3',
            'C1', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4',
            'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5',
            'PO3', 'POz', 'PO4', 'PO6', 'PO8', 'O1', 'Oz', 'O2',
        ),
        'eog': ('VEO', 'HEO'),
        'misc': ('CB1', 'CB2'),
    }
    CLASSES      = (
        'left_hand', 'right_hand', 'hands', 'feet', 'left_hand_right_foot', 'right_hand_left_foot',
        'rest',
    )

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand', 'hands', 'feet', 'left_hand_right_foot',
                                  'right_hand_left_foot', 'rest']] = (
            'left_hand', 'right_hand', 'hands', 'feet', 'left_hand_right_foot', 'right_hand_left_foot', 'rest'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 200.0,
        channel_types: Optional[Sequence[Literal['eeg', 'eog', 'misc']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBWeibo2014(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -3.0,
            tmax=tmax if tmax is not None else 4.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Weibo2014(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
