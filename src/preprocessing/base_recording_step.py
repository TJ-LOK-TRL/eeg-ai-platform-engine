# src/preprocessing/base_recording_step.py
from abc import ABC, abstractmethod
from typing import List

from src.data.recording import Recording, RecordingSpecs


class BaseRecordingStep(ABC):
    """
    A step on continuous recordings, before they are cut into trials: recordings in, recordings
    out. Every BasePreprocessor is one (applied to each recording on its own); steps that change
    the structure of the recordings (join them, crop them, pick channels by name) implement
    apply() directly.
    """

    @abstractmethod
    def apply(self, recordings: List[Recording]) -> List[Recording]:
        ...

    def output_recording_specs(self, specs: RecordingSpecs) -> RecordingSpecs:
        """
        RecordingSpecs after this step, known without reading any data. Default: unchanged.
        Override when the step changes the channels or the sampling rate.
        """
        return specs
