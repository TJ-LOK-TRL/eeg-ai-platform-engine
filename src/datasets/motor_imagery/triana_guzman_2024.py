# src/datasets/motor_imagery/triana_guzman_2024.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
from moabb.datasets import TrianaGuzman2024 as MOABBTrianaGuzman2024

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class TrianaGuzman2024(BaseMoabbMiDataset):
    """
    Dataset: Triana-Guzman 2022/2024 (sit-stand motor imagery).
    17 EEG channels (g.tec g.Nautilus PRO, motor cortex coverage), 32 subjects,
    1 session, classes: imagery_sit_to_stand / idle_sitting /
    imagery_stand_to_sit / idle_standing.
    Source: https://doi.org/10.3389/fninf.2022.961089
    Loaded via MOABB (TrianaGuzman2024), BIDS data from OpenNeuro ds005342.

    Classes: while sitting, imagine standing up (imagery_sit_to_stand) or stay
    idle (idle_sitting); while standing, imagine sitting down
    (imagery_stand_to_sit) or stay idle (idle_standing). Whole-body /
    lower-limb imagery, unlike the hand/feet tasks of the rest of the panel.

    Stimulus protocol:
        t=-7  fixation (4s), then action observation video (~2s)
        t=-1  preparation cue
        t=0   MI / idle onset
        t=4   MI end, then 4s rest
    Default window: tmin=0.0, tmax=4.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 4.0] may fail or return unexpected data.

    Note: only the offline phase is loaded (event codes 1-4, 60 trials per
    class, 240 per subject - subject 22's events file has 59
    imagery_sit_to_stand markers, 239 trials); the online-phase markers
    (101-104) in the same recording are not mapped by MOABB.
    """

    MI_WINDOW = (0.0, 4.0)
    FULL_WINDOW = (0.0, 4.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 33))
    NATIVE_SFREQ = 250.0
    TASK_DURATION = 4.0
    CHANNELS     = {
        'eeg': (
            'F3', 'Fz', 'F4', 'FC5', 'FC1', 'FC2', 'FC6', 'C3', 'Cz', 'C4', 'CP5', 'CP1', 'CP2',
            'CP6', 'P3', 'Pz', 'P4',
        ),
    }
    CLASSES      = ('imagery_sit_to_stand', 'idle_sitting', 'imagery_stand_to_sit', 'idle_standing')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['imagery_sit_to_stand', 'idle_sitting', 'imagery_stand_to_sit',
                                  'idle_standing']] = (
            'imagery_sit_to_stand', 'idle_sitting', 'imagery_stand_to_sit', 'idle_standing'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 4.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 250.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=MOABBTrianaGuzman2024(use_all_events=True),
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
    dataset = TrianaGuzman2024(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
