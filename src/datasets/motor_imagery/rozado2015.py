# src/datasets/motor_imagery/rozado2015.py

from collections.abc import Sequence
from typing import Literal, Optional
import numpy as np
import mne
from moabb.datasets import Rozado2015 as MOABBRozado2015

from src.datasets.core.base_moabb_dataset import BaseMoabbMiDataset


class _Rozado2015ByLabel(MOABBRozado2015):
    """
    MOABB's Rozado2015 with the EEG channels picked by their stream label.

    The BioSemi stream has 57 channels ('Trig1', the 32 electrodes, then EX1-EX8 and sensors),
    but MOABB 1.5 keeps the first 32 columns and names them Fp1..Cz: every name is shifted by
    one, its 'Fp1' is the flat trigger channel and the real Cz (column 33) is dropped. MOABB
    also scales the samples as BioSemi ADC counts (31.25 nV), but the stream declares every
    channel in microvolts (and its DC offsets, ~-14000, are BioSemi's usual ~-14 mV), so the
    signal came out 32x too small. This reader is the same as MOABB's except that the 32
    electrodes are selected by label and scaled from microvolts.
    """

    def _load_xdf_run(self, xdf_path):
        import pyxdf  # optional dependency, only needed for this dataset

        streams, _ = pyxdf.load_xdf(str(xdf_path))
        eeg_stream = next(s for s in streams if s['info']['type'][0] == 'EEG')
        marker_stream = next(s for s in streams if s['info']['type'][0] == 'Markers')

        labels = [c['label'][0] for c in eeg_stream['info']['desc'][0]['channels'][0]['channel']]
        picks = [labels.index(ch) for ch in self._ch_names]
        eeg_data = eeg_stream['time_series'][:, picks].T
        eeg_ts = eeg_stream['time_stamps']
        sfreq = float(eeg_stream['info']['nominal_srate'][0])

        stim = np.zeros((1, eeg_data.shape[1]))
        for marker, ts in zip(marker_stream['time_series'], marker_stream['time_stamps']):
            if marker[0] in self._MARKER_MAP:
                sample_idx = np.searchsorted(eeg_ts, ts)
                if 0 <= sample_idx < eeg_data.shape[1]:
                    stim[0, sample_idx] = self._MARKER_MAP[marker[0]]

        data = np.concatenate([1e-6 * eeg_data, stim], axis=0)
        info = mne.create_info(list(self._ch_names) + ['stim'], sfreq, ['eeg'] * len(picks) + ['stim'])
        raw = mne.io.RawArray(data=data, info=info, verbose=False)
        raw.set_montage(mne.channels.make_standard_montage('biosemi32'), on_missing='ignore')
        return raw


# MOABB warns when a dataset class name is not an abbreviation of its code ('Rozado2015').
_Rozado2015ByLabel.__name__ = 'Rozado2015'


class Rozado2015(BaseMoabbMiDataset):
    """
    Dataset: Rozado 2015 (motor imagery with pupillometry augmentation).
    32 EEG channels (BioSemi), 30 subjects, 1 session (2 runs),
    classes: left_hand / rest.
    Source: https://doi.org/10.1371/journal.pone.0121262
    Loaded via MOABB (Rozado2015), EEG only (the pupil diameter is not used).

    Stimulus protocol:
        t=0  auditory cue ("Left" or "Nothing") / MI or rest start
        t=6  auditory stop cue, then 6s break
    Default window: tmin=0.0, tmax=6.0 (MOABB's official MI interval).
    Note: full pre-cue window not verified against MOABB's interval - passing
    tmin/tmax outside [0.0, 6.0] may fail or return unexpected data.

    Note: 50 trials per subject (2 runs of 25, ~25 per class), except subjects
    16 and 18, whose files hold one run of 50 trials (75 trials in total).
    Note: the channels are read by label and scaled from microvolts (see
    _Rozado2015ByLabel) to fix two MOABB 1.5 bugs: a one-channel shift that
    named the trigger channel 'Fp1', and a 32x too small amplitude scale.
    The BioSemi data are left unreferenced (CMS/DRL), as MOABB returns them:
    a common average reference was tried and did not help consistently
    (it cleaned subjects 10 and 15 but spread bad channels in 7 and 29).
    Subject 10 is dominated by common-mode noise (8-32 Hz per-trial std
    ~330 uV against 3-8 uV for most subjects).
    Note: the recordings are XDF files inside RAR archives - loading needs
    the 'pyxdf' package, and MOABB's own extraction needs a RAR tool
    (unar/unrar/7z); on this machine they were extracted with bsdtar into
    MNE-rozado2015-data/extracted/, which MOABB finds without re-downloading.
    """

    MI_WINDOW = (0.0, 6.0)
    FULL_WINDOW = (0.0, 6.0)  # not verified beyond MOABB's default interval
    SESSIONS = ('0',)

    SUBJECTS     = tuple(range(1, 31))
    NATIVE_SFREQ = 512.0
    TASK_DURATION = 6.0
    CHANNELS     = {
        'eeg': (
            'Fp1', 'AF3', 'F7', 'F3', 'FC1', 'FC5', 'T7', 'C3', 'CP1', 'CP5', 'P7', 'P3', 'Pz',
            'PO3', 'O1', 'Oz', 'O2', 'PO4', 'P4', 'P8', 'CP6', 'CP2', 'C4', 'T8', 'FC6', 'FC2',
            'F4', 'F8', 'AF4', 'Fp2', 'Fz', 'Cz',
        ),
    }
    CLASSES      = ('left_hand', 'rest')

    def __init__(
        self,
        subjects: Sequence[int] = SUBJECTS,
        sessions: Sequence[Literal['0']] = ('0',),
        classes: Sequence[Literal['left_hand', 'rest']] = ('left_hand', 'rest'),
        tmin: Optional[float] = 0.0,
        tmax: Optional[float] = 6.0,
        fmin: float = 8,
        fmax: float = 32,
        resample: float = 512.0,
        channel_types: Optional[Sequence[Literal['eeg']]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            moabb_dataset=_Rozado2015ByLabel(),
            subjects=subjects,
            sessions=sessions,
            resample=resample,
            tmin=tmin if tmin is not None else 0.0,
            tmax=tmax if tmax is not None else 6.0,
            fmin=fmin,
            fmax=fmax,
            class_names=classes,
            channel_types=channel_types,
            channels=channels,
        )

if __name__ == '__main__':
    dataset = Rozado2015(subjects=[1, 2])
    print(dataset)
    X, y = dataset.get_data()
    print(f'X shape: {X.shape}')
    print(f'Classes: {np.unique(y)}')
