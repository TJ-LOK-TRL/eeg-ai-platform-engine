# src/evaluation/results.py
"""
Evaluation result types for the EEG framework.

EvaluationType  — intra-subject vs cross-subject.
SplitType       — how the data was split (kfold, fixed, session, ...).
SubjectResult   — per-subject predictions and labels.
EvaluationResult — full result: aggregated metrics + per-subject predictions.

EvaluationResult implements the Cacheable protocol (to_dict / from_dict) so it
can be stored directly in ContentAddressedCache / BenchmarkCache without a
wrapper type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Label type: EEG datasets use either integer class indices (motor imagery)
# or string class names (inner speech: 'up', 'down', 'left', 'right').
Label = Union[int, str]


class EvaluationType(str, Enum):
    INTRA_SUBJECT = 'intra_subject'
    CROSS_SUBJECT = 'cross_subject'


class SplitType(str, Enum):
    NONE    = 'none'         # no split — random within subject
    FIXED   = 'fixed_split'  # fixed train/test ratio within subject
    KFOLD   = 'kfold'        # k-fold cross-validation within subject
    SESSION = 'session'      # session-based split (e.g. BCI Comp IV)
    LEAVE_ONE_SESSION_OUT = 'leave_one_session_out'   # each session is the test once


@dataclass
class SubjectResult:
    """
    Per-subject predictions and ground-truth labels.

    Used to compute detailed metrics (F1, Kappa, MCC, confusion matrix)
    after evaluation, and to serialise results for caching.
    """

    subject_id: int
    y_true:     List[Label]
    y_pred:     List[Label]
    accuracy:   float
    folds:      List[Dict[str, Any]] = field(default_factory=list)   # per split: {fold, accuracy, fit_info}

    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (y_true, y_pred) as numpy arrays."""
        return np.array(self.y_true), np.array(self.y_pred)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            'subject_id': self.subject_id,
            'y_true':     self.y_true,
            'y_pred':     self.y_pred,
            'accuracy':   self.accuracy,
        }
        if self.folds:
            d['folds'] = self.folds
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> SubjectResult:
        return cls(
            subject_id= d['subject_id'],
            y_true=     d['y_true'],
            y_pred=     d['y_pred'],
            accuracy=   d['accuracy'],
            folds=      d.get('folds', []),
        )


@dataclass
class EvaluationResult:
    """
    Full evaluation result — aggregated metrics + per-subject predictions.

    Implements the Cacheable protocol (to_dict / from_dict) so it can be
    stored directly in ContentAddressedCache / BenchmarkCache.

    The random_state field records which seed was used for the split,
    ensuring results are reproducible and traceable from the cache.
    """

    evaluation:          EvaluationType
    split_type:          SplitType
    accuracy_mean:       float
    accuracy_std:        float
    per_subject:         Dict[int, float]          = field(default_factory=dict)
    per_subject_results: Dict[int, SubjectResult]  = field(default_factory=dict)
    metrics:             Optional[Dict[str, Any]]  = field(default=None)
    random_state:        Optional[int]             = field(default=None)

    # ── Cacheable protocol ────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            'evaluation':          self.evaluation.value,
            'split_type':          self.split_type.value,
            'accuracy_mean':       self.accuracy_mean,
            'accuracy_std':        self.accuracy_std,
            'per_subject':         {str(k): v for k, v in self.per_subject.items()},
            'per_subject_results': {str(k): v.to_dict() for k, v in self.per_subject_results.items()},
            'metrics':             self.metrics,
            'random_state':        self.random_state,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> EvaluationResult:
        return cls(
            evaluation=          EvaluationType(d['evaluation']),
            split_type=          SplitType(d['split_type']),
            accuracy_mean=       d['accuracy_mean'],
            accuracy_std=        d['accuracy_std'],
            per_subject=         {int(k): v for k, v in d['per_subject'].items()},
            per_subject_results= {
                int(k): SubjectResult.from_dict(v)
                for k, v in d.get('per_subject_results', {}).items()
            },
            metrics=             d.get('metrics'),
            random_state=        d.get('random_state'),
        )

    # ── metrics ───────────────────────────────────────────────────────────────

    def compute_all_metrics(self, paradigm: str = 'motor_imagery') -> Dict[str, Any]:
        """
        Compute full metrics across all subjects combined.
        Result is cached in self.metrics (lazy, computed once).
        Requires per_subject_results to be populated.
        """
        from src.evaluation.metrics import compute_metrics

        if not self.per_subject_results:
            raise RuntimeError(
                'per_subject_results is empty — '
                'run evaluation with save_predictions=True'
            )

        if self.metrics is not None:
            return self.metrics

        y_true_all = np.concatenate([np.array(r.y_true) for r in self.per_subject_results.values()])
        y_pred_all = np.concatenate([np.array(r.y_pred) for r in self.per_subject_results.values()])

        self.metrics = compute_metrics(y_true_all, y_pred_all, paradigm=paradigm)
        return self.metrics

    def per_subject_metrics(self, paradigm: str = 'motor_imagery') -> Dict[int, Dict[str, Any]]:
        """Compute metrics per subject individually."""
        from src.evaluation.metrics import compute_metrics

        if not self.per_subject_results:
            raise RuntimeError('per_subject_results is empty')

        return {
            subj: compute_metrics(
                np.array(r.y_true),
                np.array(r.y_pred),
                paradigm=paradigm,
            )
            for subj, r in self.per_subject_results.items()
        }

    # ── display ───────────────────────────────────────────────────────────────

    def __str__(self) -> str:
        lines = [
            f'[{self.evaluation.value}|{self.split_type.value}]'
            f'  Accuracy: {self.accuracy_mean:.3f} ± {self.accuracy_std:.3f}'
            + (f'  (seed={self.random_state})' if self.random_state is not None else ''),
        ]
        for subj, acc in sorted(self.per_subject.items()):
            lines.append(f'  Subject {subj:>2}: {acc:.3f}')
        return '\n'.join(lines)