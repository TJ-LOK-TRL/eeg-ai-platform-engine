# src/evaluation/evaluators/intra_fixed.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Optional

import numpy as np

from src.evaluation.evaluators.base import BaseEvaluator
from src.evaluation.evaluators.execution import execute_run
from src.evaluation.evaluators.holdout_split import HoldoutSplit, HoldoutTrials, RandomHoldout
from src.evaluation.results import EvaluationType, SplitType, SubjectResult


@dataclass
class IntraSubjectFixedEvaluator(BaseEvaluator):
    evaluation_type: ClassVar[EvaluationType] = EvaluationType.INTRA_SUBJECT
    split_type:      ClassVar[SplitType]      = SplitType.FIXED

    test_ratio:       float = 0.2
    validation_ratio: float = 0.2
    test_split:       HoldoutSplit = field(default_factory=RandomHoldout)   # which of a subject's trials test

    def _run_subject(self, subj: int, subj_idx: int, n_subjects: int) -> Optional[SubjectResult]:
        mask           = self.subject_ids == subj
        index          = np.flatnonzero(mask)
        X_subj, y_subj = self.X[mask], self.y[mask]
        groups         = self._groups(mask)
        sessions       = self.session_ids[mask] if len(self.session_ids) else np.full(len(index), '')

        train, test = self.test_split.split(
            HoldoutTrials(y=y_subj, subjects=self.subject_ids[mask], sessions=sessions, order=index),
            self.test_ratio, self.random_state,
        )
        X_train, y_train, X_val, y_val, X_test, y_test = self._preprocess_split(
            X_subj[train], y_subj[train], X_subj[test], y_subj[test], validation_ratio=self.validation_ratio,
            groups_train=groups[train], groups_test=groups[test], train_index=index[train],
        )

        score, y_pred, y_true, fit_info = execute_run(
            model=        self.model.clone(),
            X_train=      X_train,
            y_train=      y_train,
            X_val=        X_val,
            y_val=        y_val,
            X_test=       X_test,
            y_test=       y_test,
            random_state= self.random_state,
        )
        if len(y_pred) == 0:
            return None
        return SubjectResult(
            subject_id= subj,
            y_true=     y_true.tolist(),
            y_pred=     y_pred.tolist(),
            accuracy=   score,
            folds=      [{'fold': 0, 'accuracy': score, 'fit_info': fit_info}],
        )

    def describe(self) -> str:
        how = '' if self.test_split == RandomHoldout() else f' by {self.test_split!r}'
        return f'intra-subject fixed split (test={self.test_ratio:.0%}{how}, seed={self.random_state})'
