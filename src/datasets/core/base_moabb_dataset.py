from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from typing import Optional, List
from collections.abc import Sequence
from mne.io import BaseRaw
from moabb.datasets.base import BaseDataset as MOABBBase
from moabb.paradigms import MotorImagery
from moabb.datasets.preprocessing import RawToEvents
from moabb.paradigms.base import BaseParadigm

from src.data.recording import Markers, Recording
from src.datasets.core.base_dataset import BaseDataset
from src.datasets.core.paradigm import Paradigm

class BaseMoabbDataset(BaseDataset, ABC):
    """Abstract base class for datasets loaded via MOABB."""

    def __init__(
        self,
        moabb_dataset: MOABBBase,
        subjects: Sequence[int],
        sessions: Sequence[int],
        class_names: List[str],
        resample: float,
        tmin: float,
        tmax: float,
        fmin: float,
        fmax: float,
        events: Optional[List[str]] = None,
        channel_types: Optional[Sequence[str]] = ('eeg',),
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__(subjects=subjects, sessions=sessions)

        if channel_types is not None and channels is not None:
            raise ValueError("Specify either 'channel_types' or 'channels', not both: "
                             "set channel_types to None to list channels explicitly.")
        if channel_types is None and channels is None:
            raise ValueError("Specify either 'channel_types' or 'channels'.")

        self._moabb_dataset = moabb_dataset
        self._class_names = class_names
        self._resample = resample
        self._tmin = tmin
        self._tmax = tmax
        self.fmin = fmin
        self.fmax = fmax
        self._events = events
        self._channel_names = self.resolve_channels(channel_types, channels)

        self._paradigm = self._build_paradigm()
        self._moabb_metadata = None

    def load(self) -> None:
        """
        Generic MOABB load - works for all subclasses.

        Subjects are fetched from MOABB one at a time and each is filtered and converted to
        float32 before the next is read. A single paradigm.get_data(subjects=all) call first holds
        every subject's raw recording and then the float64 epochs of all of them twice (per-subject
        list + concatenation): Schirrmeister2017 needed > 60 GB of RAM for a 13.8 GB float32 result,
        which got the neural audit killed by the kernel. The result is the same: MOABB processes
        subjects independently and concatenates them in order, with a metadata index over all
        trials (ignore_index=True), which is rebuilt here before the session / class masks.
        """
        Xs, ys, metas, masks = [], [], [], []
        for subject in self.subjects:
            X, y, metadata = self._paradigm.get_data(
                dataset=self._moabb_dataset,
                subjects=[subject],
            )
            mask = np.ones(len(y), dtype=bool)
            if self._sessions is not None:
                mask &= metadata['session'].isin(self._sessions).to_numpy()
            if self._class_names is not None:
                # `events` isn't forwarded to the MOABB paradigm by most subclasses
                # (stays None), so `classes=` alone never restricted the loaded
                # labels - filter explicitly here instead. No-op when class_names
                # already equals the dataset's full native class set.
                mask &= np.isin(y, list(self._class_names))
            Xs.append(X[mask].astype(np.float32))
            ys.append(y[mask])
            metas.append(metadata)
            masks.append(mask)
            del X

        metadata = pd.concat(metas, ignore_index=True)
        self.X = np.concatenate(Xs)
        self.y = np.concatenate(ys)
        self._moabb_metadata = metadata[np.concatenate(masks)]

    def preprocess(self) -> None:
        """Placeholder - override in subclass if needed."""
        pass

    def get_raw(self, subjects: Optional[Sequence[int]] = None) -> List[Recording]:
        """
        Every recording (MOABB run) of the subjects (default: the dataset's), with every channel,
        in the unit MNE stores (volts), and one marker per trial of the selected classes and
        sessions at the start of the dataset's task interval, lasting task_duration.
        """
        if self._moabb_dataset.unit_factor != 1e6:
            raise ValueError(f'{self.name}: MOABB unit_factor {self._moabb_dataset.unit_factor}, '
                             f'expected 1e6 (data stored in volts).')
        used = self._paradigm.used_events(self._moabb_dataset)
        names = {code: name for name, code in used.items()}
        interval = self._moabb_dataset.interval
        to_events = RawToEvents(event_id=used, interval=interval)
        recordings = []
        for subject in subjects if subjects is not None else self.subjects:
            sessions = self._moabb_dataset.get_data(subjects=[subject])[subject]
            for session in [s for s in self.SESSIONS if s in sessions]:
                if self._sessions is not None and session not in self._sessions:
                    continue
                for run, raw in sessions[session].items():
                    events = to_events.transform(raw)
                    keep = np.isin([names[c] for c in events[:, 2]], self.class_names)
                    sfreq = raw.info['sfreq']
                    types = raw.get_channel_types()
                    picks = [i for i, t in enumerate(types) if t != 'stim']
                    channel_names = [raw.ch_names[i] for i in picks]
                    recordings.append(Recording(
                        data=raw.get_data(picks=picks),
                        sfreq=sfreq,
                        channel_names=channel_names,
                        channel_types=self._channel_types(channel_names, [types[i] for i in picks]),
                        unit='V',
                        markers=Markers((events[keep, 0] - raw.first_samp) / sfreq + interval[0],
                                        [names[c] for c in events[keep, 2]], self.task_duration),
                        subject=subject, session=session, run=run,
                    ))
        return recordings

    def get_data_path(self, subject: int) -> List[Path]:
        return Path(self._moabb_dataset.data_path(subject=subject))

    @property
    def n_times(self) -> int:
        # MOABB cuts the epochs at the native rate, both window ends included, and
        # resamples afterwards (checked on real data for every MOABB dataset).
        native_samples = (self.tmax - self.tmin) * self.NATIVE_SFREQ + 1
        return int(round(native_samples * self.sfreq / self.NATIVE_SFREQ))

    @property
    def class_names(self) -> List[str]:
        return self._class_names
    
    @property
    def channel_names(self) -> List[str]:
        """Channel names in the order of X: the paradigm picks them by name, in this order
        (mne.pick_channels(..., ordered=True)), so nothing has to be read from the data."""
        return list(self._channel_names)

    @property
    def tmin(self) -> float:
        return self._tmin

    @property
    def tmax(self) -> float:
        return self._tmax

    @property
    def sfreq(self) -> float:
        return self._resample

    @property
    def subjects_per_trial(self) -> np.ndarray:
        """Per-trial subject IDs from MOABB metadata."""
        if self._moabb_metadata is None:
            raise RuntimeError('Call get_data() first.')
        subjects: pd.Series = self._moabb_metadata['subject']
        return subjects.to_numpy()
    
    @property
    def sessions_per_trial(self) -> np.ndarray:
        """Per-trial session IDs from MOABB metadata."""
        if self._moabb_metadata is None:
            raise RuntimeError('Call get_data() first.')
        sessions: pd.Series = self._moabb_metadata['session']
        return sessions.to_numpy()
    
    @abstractmethod
    def _build_paradigm(self) -> BaseParadigm:...

class BaseMoabbMiDataset(BaseMoabbDataset, ABC):
    PARADIGM = Paradigm.MI   # the MOABB MotorImagery paradigm is built for every subclass

    def __init__(
        self, 
        moabb_dataset: MOABBBase, 
        subjects: Sequence[int], 
        sessions: Sequence[str],
        resample: float, 
        tmin: float, 
        tmax: float,
        fmin: float,
        fmax: float,
        class_names: List[str],
        events: Optional[List[str]] = None,
        channel_types: Optional[Sequence[str]] = ('eeg',),
        channels: Optional[Sequence[str]] = None
    ):
        super().__init__(
            moabb_dataset=moabb_dataset, 
            subjects=subjects,
            sessions=sessions,
            class_names=class_names,
            resample=resample,
            tmin=tmin,
            tmax=tmax,
            fmin=fmin,
            fmax=fmax,
            events=events,
            channel_types=channel_types,
            channels=channels
        )

    def _build_paradigm(self) -> BaseParadigm:
        return MotorImagery(
            events=self._events,
            n_classes=len(self._events) if self._events else self.n_classes,
            fmin=self.fmin,
            fmax=self.fmax,
            resample=self.sfreq,
            tmin=self.tmin,
            tmax=self.tmax,
            channels=self.channel_names,
        )

