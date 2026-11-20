# src/evaluation/evaluators/base.py
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

import numpy as np

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators.hooks import EvaluationHook, PrintProgressHook
from src.evaluation.evaluators.holdout_split import HoldoutSplit, HoldoutTrials, RandomHoldout
from src.evaluation.results import EvaluationResult, EvaluationType, SplitType, SubjectResult
from src.models.core.i_model import IModel
from src.preprocessing.base_split_step import BaseSplitStep, SplitGroups, SplitSpecs


def _fingerprint_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            # hash the buffer in place: tobytes() would copy the whole dataset first
            return hashlib.sha256(np.ascontiguousarray(value).data).hexdigest()
        else:
            return hashlib.sha256(json.dumps(value.tolist()).encode()).hexdigest()
    if isinstance(value, (IModel, BaseSplitStep)):
        return value.fingerprint()
    if callable(value):   # a plain function: its address would change the key on every run
        return f'{value.__module__}.{getattr(value, "__qualname__", type(value).__qualname__)}'
    return str(value)


@dataclass
class BaseEvaluator(ABC):
    """
    Abstract base for all evaluators.

    Subclasses declare:
      - evaluation_type : ClassVar[EvaluationType]
      - split_type      : ClassVar[SplitType]
      - protocol-specific fields
      - _run_subject()  : per-subject training and evaluation
      - describe()      : human-readable one-liner
    """

    model:        IModel
    X:            np.ndarray     = field(repr=False)
    y:            np.ndarray     = field(repr=False)
    subject_ids:  np.ndarray     = field(repr=False)
    save_dir:     Optional[str]  = field(default=None, repr=False)
    split_preprocessor: Optional[Callable[
        [np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray],
    ]] = field(default=None, repr=False)
    hooks:        List[EvaluationHook] = field(
        default_factory=lambda: [PrintProgressHook()], repr=False
    )
    random_state: int = 42
    session_ids:  np.ndarray     = field(default_factory=lambda: np.array([]), repr=False)
    validation_split: HoldoutSplit = field(default_factory=RandomHoldout)

    evaluation_type: ClassVar[EvaluationType]
    split_type:      ClassVar[SplitType]

    def run(self) -> EvaluationResult:
        unique_subjects  = np.unique(self.subject_ids)
        n                = len(unique_subjects)
        subject_scores:  Dict[int, float]        = {}
        subject_results: Dict[int, SubjectResult] = {}

        for i, subj in enumerate(unique_subjects):
            for hook in self.hooks:
                hook.on_subject_start(int(subj), i, n)

            result = self._run_subject(int(subj), i, n)

            if result is not None:
                subject_scores[result.subject_id]  = result.accuracy
                subject_results[result.subject_id] = result
                for hook in self.hooks:
                    hook.on_subject_end(result.subject_id, result)

        final = self._build_result(subject_scores, subject_results)
        for hook in self.hooks:
            hook.on_run_end(final)
        return final

    @abstractmethod
    def _run_subject(self, subj: int, subj_idx: int, n_subjects: int) -> Optional[SubjectResult]:
        ...

    def _build_result(
        self,
        subject_scores:  Dict[int, float],
        subject_results: Dict[int, SubjectResult],
    ) -> EvaluationResult:
        return EvaluationResult(
            evaluation=          self.evaluation_type,
            split_type=          self.split_type,
            accuracy_mean=       float(np.mean(list(subject_scores.values()))),
            accuracy_std=        float(np.std(list(subject_scores.values()))),
            per_subject=         subject_scores,
            per_subject_results= subject_results,
            random_state=        self.random_state,
        )

    def _groups(self, select: np.ndarray) -> np.ndarray:
        """The 'subject/session' group of the trials that select (a mask or indices) picks, for the split steps."""
        subjects = self.subject_ids[select]
        sessions = self.session_ids[select] if len(self.session_ids) else np.full(len(subjects), '')
        return np.char.add(np.char.add(subjects.astype(str), '/'), sessions.astype(str))

    def _preprocess_split(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_test:  np.ndarray, y_test:  np.ndarray,
        validation_ratio: float = 0.0,
        groups_train: Optional[np.ndarray] = None,
        groups_test:  Optional[np.ndarray] = None,
        train_index:  Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        """
        Carve the validation split out of X_train (trial-level, raw data)
        BEFORE running split_preprocessor, then run split_preprocessor on
        all three splits.

        This ordering matters: split_preprocessor may include augmentation
        steps (e.g. SlidingWindowAugmentation) that turn each training trial
        into many overlapping/near-duplicate samples. Carving validation out
        first guarantees a trial can never have some of its (near-duplicate)
        derived samples in X_train and others in X_val — the same
        train/test exclusivity guarantee this method already gave X_test,
        just extended one step earlier so it also covers X_val.

        groups_train / groups_test: each trial's 'subject/session' group (one group when None), split
        along with the validation carve-out and given to the split steps.

        train_index: the position in X of each training trial, needed with a validation; which
        trials validate is the validation_split's choice.
        """
        X_val: Optional[np.ndarray] = None
        y_val: Optional[np.ndarray] = None
        groups_val: Optional[np.ndarray] = None
        if groups_train is None:
            groups_train = np.full(len(X_train), '')
        if validation_ratio > 0:
            if train_index is None:
                raise ValueError('A validation needs train_index, the position in X of each training trial.')
            sessions = self.session_ids[train_index] if len(self.session_ids) else np.full(len(train_index), '')
            trials = HoldoutTrials(y=y_train, subjects=self.subject_ids[train_index], sessions=sessions,
                                    order=train_index)
            train, val = self.validation_split.split(trials, validation_ratio, self.random_state)
            X_val, y_val, groups_val = X_train[val], y_train[val], groups_train[val]
            X_train, y_train, groups_train = X_train[train], y_train[train], groups_train[train]

        if self.split_preprocessor is None:
            return X_train, y_train, X_val, y_val, X_test, y_test

        shape_before = X_train.shape
        if isinstance(self.split_preprocessor, BaseSplitStep):
            groups = SplitGroups(train=groups_train, val=groups_val,
                                 test=groups_test if groups_test is not None else np.full(len(X_test), ''))
            X_train, y_train, X_val, y_val, X_test, y_test = self.split_preprocessor(
                X_train, y_train, X_val, y_val, X_test, y_test, groups=groups
            )
        else:
            X_train, y_train, X_val, y_val, X_test, y_test = self.split_preprocessor(
                X_train, y_train, X_val, y_val, X_test, y_test
            )

        if not hasattr(self.split_preprocessor, 'output_specs'):
            if X_train.shape[1:] != shape_before[1:]:
                raise RuntimeError(
                    f'split_preprocessor changed shape '
                    f'(channels={shape_before[1]}, times={shape_before[2]}) -> '
                    f'(channels={X_train.shape[1]}, times={X_train.shape[2]}) '
                    f'but does not declare output_specs(). The model would have been '
                    f'built with the wrong input shape — implement output_specs() so '
                    f'callers (e.g. model_input_specs) can size it correctly.'
                )
            return X_train, y_train, X_val, y_val, X_test, y_test

        # every split against what the steps declare for it
        before = DataSpecs(n_channels=shape_before[1], n_classes=0, n_times=shape_before[2], sfreq=0)
        declared = (self.split_preprocessor.output_split_specs(SplitSpecs(before, before, before))
                    if hasattr(self.split_preprocessor, 'output_split_specs')
                    else SplitSpecs(*[self.split_preprocessor.output_specs(before)] * 3))
        for name, X, specs in (('training', X_train, declared.train), ('validation', X_val, declared.val),
                               ('test', X_test, declared.test)):
            if X is not None and X.shape[1:] != (specs.n_channels, specs.n_times):
                raise RuntimeError(
                    f'split_preprocessor declared (channels={specs.n_channels}, times={specs.n_times}) for the '
                    f'{name} trials, but the transform produced (channels={X.shape[1]}, times={X.shape[2]}). '
                    f'Fix output_specs() / output_split_specs() to match the transform.'
                )

        return X_train, y_train, X_val, y_val, X_test, y_test

    def fingerprint(self) -> str:
        _EXCLUDED = ('save_dir', 'hooks')
        payload: Dict[str, Any] = {'evaluator': self.__class__.__name__}
        for f in fields(self):
            if f.name in _EXCLUDED:
                continue
            payload[f.name] = _fingerprint_value(getattr(self, f.name))
        return json.dumps(payload, sort_keys=True, default=str)

    def describe(self) -> str:
        return self.__class__.__name__
