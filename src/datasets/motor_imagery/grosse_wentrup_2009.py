# src/datasets/motor_imagery/grosse_wentrup_2009.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import GrosseWentrup2009 as MOABBGrosseWentrup2009

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class GrosseWentrup2009(BaseMoabbMiDataset):
    """
    Dataset: Grosse-Wentrup 2009 (Munich motor imagery).
    128 EEG channels, 10 subjects, 1 session, classes: left_hand / right_hand.
    Source: https://doi.org/10.1109/TBME.2008.2009768
    Loaded via MOABB (GrosseWentrup2009).

    Note: the channels are named '1'..'128' in the distributed EEGLAB files
    (the electrode positions were digitised per subject and are not
    shipped), so there are no 10-20 names and no montage - select a subset
    by these numeric names. Data are re-referenced to the common average.
    Without positions the left/right mapping (MOABB: '10' -> left_hand,
    '20' -> right_hand) could not be checked by mu lateralisation as for the
    other left/right datasets; it does not affect within-subject decoding.

    Stimulus protocol:
        t=-3  fixation cross
        t=0   arrow (left/right) onset / haptic MI start
        t=7   arrow removed / trial end
    Default window: tmin=0.0, tmax=7.0 (MOABB's official MI interval).
    Pass tmin=None, tmax=None for the fixation period included (-3 to 7);
    the fixation markers sit 3s before every arrow in the recordings, but
    this pre-cue window was not run through MOABB.

    Note: 300 trials per subject (150 per class).
    """

    MI_WINDOW = (0.0, 7.0)
    FULL_WINDOW = (-3.0, 7.0)
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 11))
    NATIVE_SFREQ = 500.0
    TASK_DURATION = 7.0
    CHANNELS     = {
        'eeg': tuple((str(i) for i in range(1, 129))),
    }
    CLASSES      = ('left_hand', 'right_hand')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'right_hand']] = ('left_hand', 'right_hand'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 7.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 500.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBGrosseWentrup2009(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else -3.0,
            tmax=tmax if tmax is not None else 7.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = GrosseWentrup2009(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
