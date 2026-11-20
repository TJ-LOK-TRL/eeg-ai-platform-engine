# src/preprocessing/base_preprocessor.py

from abc import abstractmethod
from dataclasses import replace
from typing import List, Optional, Tuple

import numpy as np

from src.data.recording import Recording, RecordingSpecs
from src.data.data_specs import DataSpecs
from src.preprocessing.base_recording_step import BaseRecordingStep
from src.preprocessing.base_split_step import BaseSplitStep, SplitGroups


class BasePreprocessor(BaseSplitStep, BaseRecordingStep):
    """
    Abstract base for stateful EEG preprocessing.

    Preprocessing transforms X → X' deterministically (normalise, filter,
    remove artefacts). It is applied to each data split independently — the
    same transform is valid on both train and val/test data.

    Two interfaces:

    fit(X) / transform(X) / fit_transform(X)
        Core API. fit() learns parameters from X (e.g. regression coefficients
        for artefact removal). transform() applies learned parameters. Called
        directly for global preprocessing or via __call__ in a per-subject
        context.

    __call__(X_train, y_train, X_val, y_val, X_test, y_test, groups=None) -> 6-tuple
        Per-subject-preprocessor protocol. Default implementation: fit on
        X_train only, apply to train/val/test, pass y through unchanged.
        Never fits on X_val or X_test — fitting on either would leak
        held-out information into the parameters used to transform training
        data. Subclasses that also need to modify y or change n_times
        should use BaseAugmentation instead.
    """

    @abstractmethod
    def fit(self, X: np.ndarray) -> 'BasePreprocessor':
        """Fit preprocessor parameters on training data."""
        ...

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply learned parameters to data."""
        ...

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def output_specs(self, specs: DataSpecs) -> DataSpecs:
        """
        DataSpecs after this preprocessor runs. Default: unchanged.
        Override when the transform drops channels (e.g. artefact removal
        that removes EOG channels) so callers can size the model correctly
        before any data is touched.
        """
        return specs

    def __call__(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray], y_val: Optional[np.ndarray],
        X_test:  np.ndarray, y_test:  np.ndarray,
        groups:  Optional[SplitGroups] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        """
        Per-subject-preprocessor protocol.
        Fits on X_train only, applies to all splits, passes y through unchanged.
        """
        X_train = self.fit_transform(X_train)
        X_val   = self.transform(X_val) if X_val is not None else None
        X_test  = self.transform(X_test)
        return X_train, y_train, X_val, y_val, X_test, y_test

    def apply(self, recordings: List[Recording]) -> List[Recording]:
        """
        Recording-step protocol: fit and transform each recording on its own, as one signal
        (1, n_channels, n_times). The sampling rate follows output_specs; markers are in seconds,
        so resampling leaves them valid. A change of the time axis other than resampling, or of
        the channels, cannot be carried onto the recording's markers and channel names: such a
        transform belongs after epoching, or in a step that implements apply() itself.
        """
        out = []
        for rec in recordings:
            specs = self.output_specs(DataSpecs(n_channels=rec.n_channels, n_classes=0,
                                                n_times=rec.n_times, sfreq=rec.sfreq))
            data = self.fit_transform(rec.data[None])[0]
            expected = round(rec.n_times * specs.sfreq / rec.sfreq)
            if data.shape[-1] != expected or data.shape[0] != rec.n_channels:
                raise ValueError(
                    f'{self!r} turned a recording of shape {rec.data.shape} into {data.shape} '
                    f'(expected ({rec.n_channels}, {expected}) at {specs.sfreq} Hz): it changes the '
                    f'time axis or the channels, which a recording step must handle itself.')
            out.append(rec.with_data(data, sfreq=specs.sfreq))
        return out

    def output_recording_specs(self, specs: RecordingSpecs) -> RecordingSpecs:
        """As apply(): the sampling rate follows output_specs, the channels stay."""
        rate = self.output_specs(DataSpecs(n_channels=len(specs.channel_names), n_classes=0,
                                           n_times=0, sfreq=specs.sfreq)).sfreq
        return replace(specs, sfreq=rate)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}()'