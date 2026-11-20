import inspect
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar, Optional, Tuple, Dict, TypeVar, List, Type
from src.data.data_specs import DataSpecs
from src.data.recording import Recording, RecordingSpecs
from src.datasets.core.paradigm import Paradigm

T = TypeVar('T', bound='BaseDataset')

class BaseDataset(ABC):
    """
    Abstract base class for all EEG datasets.

    Every concrete dataset declares its static facts as class constants
    (annotated below, never given a value here so nothing is inherited by
    accident):

        SUBJECTS      every subject id the dataset can load (the full list,
                      not the constructor default); None only for synthetic data
        SESSIONS      every session label, in the order they were recorded (get_raw()
                      returns the recordings in this order); () when the loader exposes no split
        NATIVE_SFREQ  sampling rate of the data the loader reads, before any
                      resampling (with 'resample' it fixes the trial length);
                      None only for synthetic data
        CHANNELS      channel type -> channel names: every channel get_raw()
                      returns, each under its type (channel_types selects among them)
        CLASSES       every class label
        TASK_DURATION seconds the task of each trial lasts from its marker; None
                      when the trials have no fixed duration (and for synthetic data)
        PARADIGM      the Paradigm; unlike the facts above it belongs to a family
                      of datasets, so an abstract base may declare it for all its
                      subclasses (BaseMoabbMiDataset, BaseImagedSpeechDataset)

    The contract is checked when each subclass is defined (import time), not
    when it is first instantiated:
      - a class listing ABC directly in its bases is an abstract intermediate
        base: it is exempt, must not define any of these constants and cannot
        be instantiated;
      - every other class must implement every abstract member and declare
        every constant (itself or through a concrete ancestor), with a valid value.
    """

    SUBJECTS:      ClassVar[Optional[Tuple[int, ...]]]
    SESSIONS:      ClassVar[Tuple[Any, ...]]
    NATIVE_SFREQ:  ClassVar[Optional[float]]
    CHANNELS:      ClassVar[Dict[str, Tuple[str, ...]]]
    CLASSES:       ClassVar[Tuple[str, ...]]
    TASK_DURATION: ClassVar[Optional[float]]
    PARADIGM:      ClassVar[Paradigm]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        abstract_base = ABC in cls.__bases__
        for name in _STATIC_FACTS:
            if abstract_base and name in vars(cls):
                raise TypeError(f'{cls.__name__} is an abstract base and must not define {name}: '
                                f'concrete datasets declare their own.')
        if abstract_base:
            return
        if inspect.isabstract(cls):
            missing = sorted(n for n, v in inspect.getmembers(cls) if getattr(v, '__isabstractmethod__', False))
            raise TypeError(f'{cls.__name__} does not implement: {", ".join(missing)}')
        problems = [problem for name, check in _STATIC_FACTS.items() for problem in _check_fact(cls, name, check)]
        if not isinstance(getattr(cls, 'PARADIGM', None), Paradigm):
            problems.append('PARADIGM must be a Paradigm (declared by the class or a base)')
        if problems:
            raise TypeError(f'{cls.__name__} has invalid static facts: ' + '; '.join(problems))

    def __new__(cls, *args: Any, **kwargs: Any) -> 'BaseDataset':
        # The ABC marker must also block instantiation: an abstract base may have no
        # abstract member left, which Python would allow.
        if ABC in cls.__bases__:
            raise TypeError(f"Can't instantiate {cls.__name__}: it is an abstract base (ABC in its bases).")
        return super().__new__(cls)

    def __init__(self, subjects: Sequence[int], sessions: Sequence[str]):
        self.X: Optional[np.ndarray] = None  # (n_trials, n_channels, n_times)
        self.y: Optional[np.ndarray] = None  # (n_trials,)
        self._is_loaded: bool = False
        self._subjects = list(subjects)
        self._sessions = list(sessions)

    @classmethod
    def has_channel_type(cls, ch_type: str) -> bool:
        return ch_type in cls.CHANNELS

    @classmethod
    def _channel_types(cls, names: Sequence[str], reported: Optional[Sequence[str]] = None) -> List[str]:
        """The type of each channel: the declared one (CHANNELS), else the type the file reports,
        except that an undeclared channel the file calls 'eeg' is 'misc'."""
        declared = {name: kind for kind, kind_names in cls.CHANNELS.items() for name in kind_names}
        reported = list(reported) if reported is not None else ['misc'] * len(names)
        return [declared.get(n, 'misc' if r == 'eeg' else r) for n, r in zip(names, reported)]

    @classmethod
    def resolve_channels(cls, channel_types: Optional[Sequence[str]], channels: Optional[Sequence[str]]) -> List[str]:
        """Channel names in data order: the CHANNELS of each type in turn, or the explicit list.
        Raises ValueError for a type or a name the dataset does not declare."""
        if channel_types is not None:
            unknown = [t for t in channel_types if t not in cls.CHANNELS]
            if unknown:
                raise ValueError(f'{cls.__name__} has no channel type {unknown} (declared: {sorted(cls.CHANNELS)}).')
            return [name for ch_type in channel_types for name in cls.CHANNELS[ch_type]]
        declared = {name for names in cls.CHANNELS.values() for name in names}
        unknown = [name for name in channels or [] if name not in declared]
        if unknown:
            raise ValueError(f'{cls.__name__} has no channel {unknown}.')
        return list(channels or [])

    @property
    @abstractmethod
    def class_names(self) -> List[str]:...

    @property
    @abstractmethod
    def channel_names(self) -> List[str]:...

    @property
    @abstractmethod
    def sfreq(self) -> float:...

    @property
    def paradigm(self) -> Paradigm:
        return self.PARADIGM

    @property
    @abstractmethod
    def tmin(self) -> float: ...

    @property
    @abstractmethod
    def tmax(self) -> float: ...

    @property
    @abstractmethod
    def n_times(self) -> int:
        """Samples per trial, computed without reading any data (from the window, the
        sampling rates and the loader's own rules). get_data() checks X against it."""

    @property
    @abstractmethod
    def subjects_per_trial(self) -> np.ndarray:...

    @property
    @abstractmethod  
    def sessions_per_trial(self) -> np.ndarray:...

    @abstractmethod
    def get_data_path(self, subject: int) -> List[Path]:...

    @abstractmethod
    def load(self) -> None:
        """Load raw data into self.X and self.y."""
        pass

    @abstractmethod
    def preprocess(self) -> None:
        """Apply basic preprocessing (filtering, epoching, etc.)."""
        pass

    @abstractmethod
    def get_raw(self, subjects: Optional[Sequence[int]] = None) -> List[Recording]:
        """
        The data as the source stores it, for the subjects (default: the dataset's): one Recording
        per stored segment (a run, or a single trial when the source keeps only cut trials), with
        every channel, a marker per trial of the selected classes and sessions at the start of its
        task and lasting task_duration, and no processing.
        """

    @classmethod
    def get_default(cls: Type[T], **kwargs) -> T:
        return cls(**kwargs)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    @property
    def n_subjects(self) -> int:
        return len(self.subjects)
    
    @property
    def n_sessions(self) -> int:
        return len(self.sessions)

    @property
    def specs(self) -> DataSpecs:
        return DataSpecs(
            n_channels=self.n_channels,
            n_classes=self.n_classes,
            n_times=self.n_times,
            sfreq=self.sfreq
        )

    @property
    def task_duration(self) -> Optional[float]:
        """Seconds the task of each trial get_raw() returns lasts: TASK_DURATION, unless the
        dataset's parameters choose a task of another duration."""
        return self.TASK_DURATION

    @property
    def recording_specs(self) -> RecordingSpecs:
        """What get_raw() returns, known without reading any data."""
        return RecordingSpecs(
            sfreq=float(self.NATIVE_SFREQ),
            channel_names=[name for names in self.CHANNELS.values() for name in names],
            channel_types=[kind for kind, names in self.CHANNELS.items() for _ in names],
            task_duration=self.task_duration,
        )

    @property
    def subjects(self) -> List[int]:
        return self._subjects

    @property
    def sessions(self) -> List[str]:
        return self._sessions

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @property  
    def dataset_info(self) -> Dict:
        """Info dict for generate_report - extracted automatically."""
        return {
            'n_subjects':        self.n_subjects,
            'n_classes':         self.n_classes,
            'n_channels':        self.n_channels,
            'sfreq':             self.sfreq,
            'trials_per_subject': (
                len(self.X) // len(np.unique(self.subjects_per_trial))
                if self.X is not None and len(self.subjects_per_trial) > 0
                else '?'
            ),
        }

    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess if not done yet, then return X, y."""
        if not self._is_loaded:
            self.load()
            self.preprocess()
            expected = (self.n_channels, self.n_times)
            if tuple(self.X.shape[1:]) != expected:
                raise RuntimeError(
                    f'{self.__class__.__name__} loaded trials of shape (channels, samples) = '
                    f'{tuple(self.X.shape[1:])}, but its specs say {expected}: the loader and '
                    f'channel_names / n_times disagree.'
                )
            self._is_loaded = True
        return self.X, self.y

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}('
            f'subjects={self.subjects}, '
            f'n_classes={self.n_classes}, '
            f'channels={self.n_channels})'
        )


# ── static facts contract ─────────────────────────────────────────────────────

def _unique_tuple(value: Any, item_ok: Callable[[Any], bool]) -> bool:
    return isinstance(value, tuple) and all(item_ok(v) for v in value) and len(set(value)) == len(value)


def _is_id(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _is_name(v: Any) -> bool:
    return isinstance(v, str) and v != ''


# name -> (validity check, what a valid value looks like)
_STATIC_FACTS: Dict[str, Tuple[Callable[[Any], bool], str]] = {
    'SUBJECTS':     (lambda v: v is None or (_unique_tuple(v, _is_id) and len(v) > 0),
                     'a non-empty tuple of unique positive ints, or None for synthetic data'),
    'SESSIONS':     (lambda v: isinstance(v, tuple) and len(set(v)) == len(v),
                     'a tuple of unique session labels (empty when there is no session split)'),
    'NATIVE_SFREQ': (lambda v: v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0),
                     'a positive number of Hz, or None for synthetic data'),
    'CHANNELS':     (lambda v: isinstance(v, dict) and len(v) > 0 and all(
                         _is_name(k) and _unique_tuple(names, _is_name) and len(names) > 0 for k, names in v.items()),
                     'a non-empty dict of channel type -> non-empty tuple of unique names'),
    'CLASSES':      (lambda v: _unique_tuple(v, _is_name) and len(v) > 0,
                     'a non-empty tuple of unique class labels'),
    'TASK_DURATION': (lambda v: v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0),
                      'a positive number of seconds, or None when the trials have no fixed duration'),
}


def _check_fact(cls: type, name: str, check: Tuple[Callable[[Any], bool], str]) -> List[str]:
    """Problems with one static fact of a concrete dataset class ([] when valid)."""
    owner = next((klass for klass in cls.__mro__ if name in vars(klass)), None)
    if owner is None:
        return [f'{name} is not declared']
    if ABC in owner.__bases__:
        return [f'{name} comes from the abstract base {owner.__name__}']
    is_valid, expected = check
    if not is_valid(getattr(cls, name)):
        return [f'{name} must be {expected}']
    return []
