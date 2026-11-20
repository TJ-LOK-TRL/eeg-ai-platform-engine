# src/preprocessing/recording_steps.py
"""Steps that change the structure of recordings, so they implement apply() themselves."""
from dataclasses import replace
from itertools import groupby
from typing import ClassVar, Dict, List, Literal, Optional, Sequence

import numpy as np

from src.data.recording import Markers, Recording, RecordingSpecs, Unit
from src.preprocessing.base_recording_step import BaseRecordingStep

ChannelType = Literal['eeg', 'eog', 'emg', 'ecg', 'misc']


class SelectChannels(BaseRecordingStep):
    """Keep channels by name (in the given order) or by type (in recording order)."""

    def __init__(self, channels: Optional[Sequence[str]] = None, types: Optional[Sequence[ChannelType]] = None):
        if (channels is None) == (types is None):
            raise ValueError('SelectChannels needs exactly one of channels or types.')
        self.channels = list(channels) if channels is not None else None
        self.types = list(types) if types is not None else None

    def apply(self, recordings: List[Recording]) -> List[Recording]:
        return [rec.pick(self._indices(rec.channel_names, rec.channel_types,
                                       f'recording {rec.subject}/{rec.session}/{rec.run}')) for rec in recordings]

    def output_recording_specs(self, specs: RecordingSpecs) -> RecordingSpecs:
        picked = self._indices(specs.channel_names, specs.channel_types, 'the recordings')
        return replace(specs, channel_names=[specs.channel_names[i] for i in picked],
                       channel_types=[specs.channel_types[i] for i in picked])

    def _indices(self, names: List[str], types: List[str], where: str) -> List[int]:
        if self.types is not None:
            return [i for i, t in enumerate(types) if t in self.types]
        missing = [c for c in self.channels if c not in names]
        if missing:
            raise ValueError(f'Channels {missing} are not among the channels of {where}.')
        return [names.index(c) for c in self.channels]

    def __repr__(self) -> str:
        return f'SelectChannels(channels={self.channels}, types={self.types})'


class ConcatenateRecordings(BaseRecordingStep):
    """
    Join consecutive recordings of the same session (or subject) end to end into one, in order,
    shifting each one's markers by the duration before it. Recordings must share channels,
    sampling rate and unit.
    """

    def __init__(self, by: Literal['session', 'subject'] = 'session'):
        self.by = by

    def apply(self, recordings: List[Recording]) -> List[Recording]:
        key = (lambda r: (r.subject, r.session)) if self.by == 'session' else (lambda r: r.subject)
        return [self._join(list(group)) for _, group in groupby(recordings, key=key)]

    @staticmethod
    def _join(parts: List[Recording]) -> Recording:
        first = parts[0]
        for p in parts[1:]:
            if p.sfreq != first.sfreq or p.channel_names != first.channel_names or p.unit != first.unit:
                raise ValueError(f'Recordings {first.run} and {p.run} differ in sfreq, channels or unit.')
        starts = np.cumsum([0.0] + [p.duration for p in parts[:-1]])
        return Recording(
            data=np.concatenate([p.data for p in parts], axis=1), sfreq=first.sfreq,
            channel_names=list(first.channel_names), channel_types=list(first.channel_types), unit=first.unit,
            markers=Markers.concatenate([p.markers.shifted(s) for p, s in zip(parts, starts)]),
            subject=first.subject, session=first.session if len({p.session for p in parts}) == 1 else '',
            run='+'.join(p.run for p in parts),
        )

    def __repr__(self) -> str:
        return f'ConcatenateRecordings(by={self.by!r})'


class ToMicrovolts(BaseRecordingStep):
    """Scale each recording from the unit it is stored in to microvolts."""

    FACTORS: ClassVar[Dict[Unit, float]] = {'V': 1e6, 'uV': 1.0}

    def apply(self, recordings: List[Recording]) -> List[Recording]:
        return [rec.with_data(rec.data * self.FACTORS[rec.unit], unit='uV') for rec in recordings]

    def __repr__(self) -> str:
        return 'ToMicrovolts()'
