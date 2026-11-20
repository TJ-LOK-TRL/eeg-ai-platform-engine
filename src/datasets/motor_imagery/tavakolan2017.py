# src/datasets/motor_imagery/tavakolan2017.py

import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Optional
import numpy as np
from moabb.datasets import Tavakolan2017 as MOABBTavakolan2017
from moabb.datasets import download as dl

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class _Tavakolan2017BySessionZip(MOABBTavakolan2017):
    """
    MOABB's Tavakolan2017 with each session's .DAT found through its session zip.

    MOABB 1.5 looks for '*Se01*.DAT' .. '*Se04*.DAT', but the first-session zips of P02 and
    P03 (P02_Se01.zip, P03_Se01.zip) hold a file named 'HS001R01.DAT', so that session was
    silently skipped (180 of 240 trials). The session zips stay next to the extracted files
    and name the .DAT that belongs to each session.

    MOABB also multiplies BCI2kReader's signals by SourceChGain, but BCI2kReader already
    returns them gain-scaled in microvolts, so the gain was applied twice (signal 1/0.0238 =
    ~42x too small, 8-32 Hz per-trial std ~0.12 uV against 3-5 uV in the other datasets).
    """

    def _read_bci2000_dat(self, dat_path):
        from BCI2kReader.BCI2kReader import BCI2kReader  # optional dependency

        raw = super()._read_bci2000_dat(dat_path)
        # Undo MOABB's second application of the gain (it parses the same header value).
        gain_str = BCI2kReader(dat_path).parameters['SourceChGain'][0]
        gain_uv = float(re.match(r'([0-9.eE+-]+)', gain_str).group(1))
        return raw.apply_function(lambda x: x / gain_uv, picks='eeg', channel_wise=False)

    def _get_single_subject_data(self, subject):
        self.data_path(subject)
        subj_dir = Path(dl.get_dataset_path(self.code, None)) / f'MNE-{self.code.lower()}-data' / f'P{subject:02d}'
        sessions = {}
        for ses_idx in range(1, 5):
            ses_zip = subj_dir / f'P{subject:02d}_Se{ses_idx:02d}.zip'
            if ses_zip.is_file():
                with zipfile.ZipFile(ses_zip) as zf:
                    names = [Path(m).name for m in zf.namelist()
                             if m.upper().endswith('.DAT') and not m.startswith('__MACOSX')]
                dat_files = [subj_dir / n for n in names if (subj_dir / n).is_file()]
            else:
                dat_files = sorted(subj_dir.glob(f'*Se{ses_idx:02d}*.DAT'))
            if not dat_files:
                raise FileNotFoundError(f'No .DAT for Tavakolan2017 subject {subject} session {ses_idx}')
            sessions[str(ses_idx - 1)] = {'0': self._read_bci2000_dat(str(dat_files[0]))}
        return sessions


# MOABB warns when a dataset class name is not an abbreviation of its code ('Tavakolan2017').
_Tavakolan2017BySessionZip.__name__ = 'Tavakolan2017'


class Tavakolan2017(BaseMoabbMiDataset):
    """
    Dataset: Tavakolan 2017 (three imaginary states of the same upper extremity).
    32 EEG channels (EGI HydroCel-32, named E1..E32), 12 subjects, 4 sessions,
    classes: rest / right_hand / right_elbow_flexion.
    Source: https://doi.org/10.1371/journal.pone.0174161
    Loaded via MOABB (Tavakolan2017).

    Note: all classes are imagery of the RIGHT arm - 'right_hand' is MOABB's
    name for the grasp task (open/close the fingers), 'right_elbow_flexion'
    is forearm up/down - so the left/right lateralisation checks used for the
    other datasets do not apply here.
    Note: the recordings also contain a 4th task (reach and hold a glass,
    StimulusCode 4) that MOABB does not map, following the paper's 3 classes.

    Stimulus protocol:
        t=0  visual cue onset / MI start
        t=3  MI end, then 4-6s rest
    Default window: tmin=0.0, tmax=3.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 3.0] may fail or return unexpected data.

    Note: 20 trials per class per session, 240 trials per subject.
    Note: the session files are resolved through the session zips (see
    _Tavakolan2017BySessionZip) - MOABB 1.5 silently drops the first session
    of P02 and P03, whose .DAT has a different name - and the double gain
    scaling of MOABB 1.5 (~42x too small amplitudes) is undone there.
    Note: the BCI2000 .DAT files need the 'BCI2kReader' package.
    """

    MI_WINDOW = (0.0, 3.0)
    FULL_WINDOW = (0.0, 3.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0', '1', '2', '3')

    SUBJECTS     = tuple(range(1, 13))
    NATIVE_SFREQ = 1000.0
    TASK_DURATION = 3.0
    CHANNELS     = {
        'eeg': tuple((f'E{i}' for i in range(1, 33))),
    }
    CLASSES      = ('rest', 'right_hand', 'right_elbow_flexion')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0', '1', '2', '3']] = ('0', '1', '2', '3'),
        classes: Sequence[Literal['rest', 'right_hand', 'right_elbow_flexion']] = ('rest', 'right_hand', 'right_elbow_flexion'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 3.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 1000.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=_Tavakolan2017BySessionZip(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 3.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Tavakolan2017(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
