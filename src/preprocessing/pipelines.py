from dataclasses import replace
from typing import List, Optional, Sequence
import numpy as np
from src.data.recording import Recording, RecordingSpecs
from src.data.trial_set import TrialSet
from src.datasets.core.base_dataset import BaseDataset
from src.data.data_specs import DataSpecs
from src.preprocessing.base_preprocessor import BasePreprocessor
from src.preprocessing.base_recording_step import BaseRecordingStep
from src.preprocessing.epoching import BaseEpoching


class PreprocessingPipeline(BasePreprocessor):
    """Chain of preprocessors applied sequentially."""

    def __init__(self, steps: List[BasePreprocessor]):
        self.steps = steps

    def fit(self, X: np.ndarray) -> 'PreprocessingPipeline':
        for step in self.steps:
            step.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        for step in self.steps:
            X = step.transform(X)
        return X

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        for step in self.steps:
            specs = step.output_specs(specs)
        return specs

    def __repr__(self) -> str:
        steps_str = ' -> '.join(str(s) for s in self.steps)
        return f'PreprocessingPipeline([{steps_str}])'


class RecordingPipeline(BaseRecordingStep):
    """
    Chain of recording steps applied in order; itself a recording step, so pipelines nest.

    subjects, sessions and runs restrict the pipeline to the recordings that match every one
    given; the other recordings pass through unchanged. When the steps keep the number of
    recordings, each one goes back to its place; otherwise the results take the place of the
    first selected recording. Such a selection adapts some recordings to the rest, so the specs
    of the recordings as a whole stay as they were.
    """

    def __init__(
        self,
        steps:    List[BaseRecordingStep],
        subjects: Optional[Sequence[int]] = None,
        sessions: Optional[Sequence[str]] = None,
        runs:     Optional[Sequence[str]] = None,
    ):
        self.steps = steps
        self.subjects = list(subjects) if subjects is not None else None
        self.sessions = [str(s) for s in sessions] if sessions is not None else None
        self.runs = [str(r) for r in runs] if runs is not None else None

    def _selects(self, rec: Recording) -> bool:
        return ((self.subjects is None or rec.subject in self.subjects)
                and (self.sessions is None or str(rec.session) in self.sessions)
                and (self.runs is None or str(rec.run) in self.runs))

    def apply(self, recordings: List[Recording]) -> List[Recording]:
        places = [i for i, rec in enumerate(recordings) if self._selects(rec)]
        if not places:
            return list(recordings)
        processed = [recordings[i] for i in places]
        for step in self.steps:
            processed = step.apply(processed)
        out = list(recordings)
        if len(processed) == len(places):
            for i, rec in zip(places, processed):
                out[i] = rec
            return out
        before = recordings[:places[0]]
        after = [rec for i, rec in enumerate(recordings) if i > places[0] and i not in places]
        return before + processed + after

    def output_recording_specs(self, specs: RecordingSpecs) -> RecordingSpecs:
        if self._has_selection():
            return specs
        for step in self.steps:
            specs = step.output_recording_specs(specs)
        return specs

    def _has_selection(self) -> bool:
        return any(value is not None for value in (self.subjects, self.sessions, self.runs))

    def __repr__(self) -> str:
        selection = ''.join(f', {name}={value}' for name, value in
                            (('subjects', self.subjects), ('sessions', self.sessions), ('runs', self.runs))
                            if value is not None)
        return f'RecordingPipeline([{" -> ".join(str(s) for s in self.steps)}]{selection})'



class TrialPipeline:
    """
    From a dataset to the trials every evaluation receives, in three stages: on_recordings runs
    on the recordings, epoching cuts them into trials, and on_trials runs once on the trials of
    every subject together. Each stage takes a single step or a pipeline; only the epoching is
    required.
    """

    def __init__(
        self,
        *,
        on_recordings: Optional[BaseRecordingStep] = None,
        epoching:      BaseEpoching,
        on_trials:     Optional[BasePreprocessor] = None,
    ):
        self.on_recordings = on_recordings
        self.epoching = epoching
        self.on_trials = on_trials

    def load(self, dataset: BaseDataset) -> TrialSet:
        """
        The trials of every subject of the dataset. Each subject's recordings are read and cut
        before the next subject's, so only trials accumulate in memory. Raises when the trials
        contradict specs(dataset).
        """
        parts = []
        for subject in dataset.subjects:
            recordings = dataset.get_raw([subject])
            if self.on_recordings is not None:
                recordings = self.on_recordings.apply(recordings)
            parts.append(self.epoching.apply(recordings))
        trials = TrialSet.concatenate(parts)
        if self.on_trials is not None:
            X = self.on_trials.fit_transform(trials.X)
            if X.shape[1] != trials.X.shape[1]:
                raise ValueError(f'{self.on_trials!r} turned {trials.X.shape[1]} channels into {X.shape[1]}, so the '
                                 f'trials lose their channel names: a step that drops channels runs on the splits.')
            trials = replace(trials, X=X, sfreq=self.on_trials.output_specs(trials.specs).sfreq)
        found, expected = trials.specs, self.specs(dataset)
        if (found.n_channels, found.n_times, found.sfreq) != (expected.n_channels, expected.n_times, expected.sfreq):
            raise ValueError(f'{dataset.name} gave trials with {found}, but the specs known without data are '
                             f'{expected}: the dataset or a step declares its specs wrong.')
        return trials

    def specs(self, dataset: BaseDataset) -> DataSpecs:
        """The DataSpecs of load(dataset), known without reading any data."""
        recordings = dataset.recording_specs
        if self.on_recordings is not None:
            recordings = self.on_recordings.output_recording_specs(recordings)
        specs = DataSpecs(n_channels=len(recordings.channel_names), n_classes=dataset.n_classes,
                          n_times=self.epoching.n_times(recordings), sfreq=recordings.sfreq)
        return self.on_trials.output_specs(specs) if self.on_trials is not None else specs

    def __repr__(self) -> str:
        return (f'TrialPipeline(on_recordings={self.on_recordings!r}, epoching={self.epoching!r}, '
                f'on_trials={self.on_trials!r})')
