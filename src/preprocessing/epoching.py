# src/preprocessing/epoching.py
"""Epoching: cut continuous recordings into trials. The only step that turns recordings into a
TrialSet, so it is the boundary between recording steps and trial steps. Trials are float32,
whatever the dtype of the recordings. Every window includes its start and excludes its end, so a
window of d seconds holds round(d * sfreq) samples."""
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np

from src.data.recording import Recording, RecordingSpecs
from src.data.trial_set import TrialSet


class BaseEpoching(ABC):

    @abstractmethod
    def cut(self, rec: Recording) -> Tuple[List[np.ndarray], List]:
        """The trials of one recording: their signals (n_channels, n_times) and labels."""

    @abstractmethod
    def n_times(self, specs: RecordingSpecs) -> int:
        """Samples per trial cut from recordings described by specs, known without reading any data."""

    def apply(self, recordings: List[Recording]) -> TrialSet:
        if not recordings or len({(r.sfreq, tuple(r.channel_names), r.unit) for r in recordings}) != 1:
            raise ValueError('Epoching needs recordings that share sampling rate, channels and unit.')
        X, y, subjects, sessions = [], [], [], []
        for rec in recordings:
            signals, labels = self.cut(rec)
            X += signals
            y += labels
            subjects += [rec.subject] * len(labels)
            sessions += [rec.session] * len(labels)
        if not X:
            raise ValueError(f'{self!r} cut no trial from the recordings of subject(s) '
                             f'{sorted({r.subject for r in recordings})}.')
        lengths = sorted({x.shape[-1] for x in X})
        if len(lengths) > 1:
            raise ValueError(f'{self!r} cut trials of {lengths} samples: the trials must share one length.')
        first = recordings[0]
        return TrialSet(X=np.stack(X).astype(np.float32), y=np.asarray(y), subjects=np.asarray(subjects),
                        sessions=np.asarray(sessions), sfreq=first.sfreq, channel_names=list(first.channel_names))


class EventEpoching(BaseEpoching):
    """
    One trial per marker: the window from tmin to tmax seconds around it, i.e. the samples from
    round(tmin * sfreq) to round(tmax * sfreq) after the marker's sample, end excluded. Without
    tmin and tmax the window is the marker's own task, from 0 to its duration; markers without a
    duration (trials of variable length) need an explicit window.

    baseline (start, stop), in seconds around the marker with the same rule, subtracts from each
    trial and channel the mean of those samples, e.g. (-0.1, 0) for the 100 ms before the marker.
    Trials whose window or baseline does not fit inside the recording are dropped.
    """

    def __init__(
        self,
        tmin:     Optional[float] = None,
        tmax:     Optional[float] = None,
        baseline: Optional[Tuple[float, float]] = None,
    ):
        if (tmin is None) != (tmax is None):
            raise ValueError('EventEpoching needs both tmin and tmax, or neither (the task duration of each marker).')
        if tmin is not None and not tmin < tmax:
            raise ValueError(f'tmin must be below tmax, got {tmin} and {tmax}.')
        if baseline is not None and not baseline[0] < baseline[1]:
            raise ValueError(f'The baseline must start before it stops, got {tuple(baseline)}.')
        self.tmin, self.tmax = tmin, tmax
        self.baseline = tuple(baseline) if baseline is not None else None

    def _window(self, duration: Optional[float]) -> Tuple[float, float]:
        if self.tmin is not None:
            return self.tmin, self.tmax
        if duration is None or np.isnan(duration):
            raise ValueError('The markers have no task duration (trials of variable length): '
                             'give EventEpoching a tmin and tmax.')
        return 0.0, duration

    def n_times(self, specs: RecordingSpecs) -> int:
        tmin, tmax = self._window(specs.task_duration)
        return int(np.round(tmax * specs.sfreq)) - int(np.round(tmin * specs.sfreq))

    def cut(self, rec: Recording) -> Tuple[List[np.ndarray], List]:
        signals, labels = [], []
        for onset, label, duration in zip(rec.markers.onsets, rec.markers.labels, rec.markers.durations):
            sample = int(np.round(onset * rec.sfreq))
            a, b = self._samples(sample, self._window(duration), rec.sfreq)
            c, d = self._samples(sample, self.baseline, rec.sfreq) if self.baseline is not None else (a, b)
            if min(a, c) >= 0 and max(b, d) <= rec.n_times:
                trial = rec.data[:, a:b]
                if self.baseline is not None:
                    trial = trial - rec.data[:, c:d].mean(axis=1, keepdims=True)
                signals.append(trial)
                labels.append(label)
        return signals, labels

    @staticmethod
    def _samples(sample: int, window: Tuple[float, float], sfreq: float) -> Tuple[int, int]:
        """The [start, stop) samples of a window in seconds around the marker at this sample."""
        return sample + int(np.round(window[0] * sfreq)), sample + int(np.round(window[1] * sfreq))

    def __repr__(self) -> str:
        args = [] if self.tmin is None else [f'tmin={self.tmin}', f'tmax={self.tmax}']
        if self.baseline is not None:
            args.append(f'baseline={self.baseline}')
        return f'EventEpoching({", ".join(args)})'


class FixedLengthEpoching(BaseEpoching):
    """
    Consecutive windows of `length` seconds, one every `step` seconds, from the first marker on.
    Each window takes the label of the last marker at or before its start, so a recording whose
    trials last until the next marker (variable-length trials) is cut into labelled windows.
    """

    def __init__(self, length: float, step: float):
        if length <= 0 or step <= 0:
            raise ValueError(f'length and step must be positive, got {length} and {step}.')
        self.length, self.step = length, step

    def n_times(self, specs: RecordingSpecs) -> int:
        return int(np.round(self.length * specs.sfreq))

    def cut(self, rec: Recording) -> Tuple[List[np.ndarray], List]:
        if not len(rec.markers):
            return [], []
        n, hop = int(np.round(self.length * rec.sfreq)), int(np.round(self.step * rec.sfreq))
        order = np.argsort(rec.markers.onsets)
        onsets = np.round(rec.markers.onsets[order] * rec.sfreq).astype(int)
        labels = rec.markers.labels[order]
        signals, out_labels = [], []
        for a in range(max(onsets[0], 0), rec.n_times - n + 1, hop):
            signals.append(rec.data[:, a:a + n])
            out_labels.append(labels[np.searchsorted(onsets, a, side='right') - 1])
        return signals, out_labels

    def __repr__(self) -> str:
        return f'FixedLengthEpoching(length={self.length}, step={self.step})'
