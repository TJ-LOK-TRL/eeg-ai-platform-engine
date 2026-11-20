# src/evaluation/evaluators/cross_subject.py
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional

import numpy as np

from src.evaluation.evaluators.base import BaseEvaluator
from src.evaluation.evaluators.execution import execute_run
from src.evaluation.results import EvaluationType, SplitType, SubjectResult


@dataclass
class CrossSubjectEvaluator(BaseEvaluator):
    evaluation_type: ClassVar[EvaluationType] = EvaluationType.CROSS_SUBJECT
    split_type:      ClassVar[SplitType]      = SplitType.NONE

    validation_ratio: float = 0.1

    def _run_subject(self, subj: int, _subj_idx: int, _n_subjects: int) -> Optional[SubjectResult]:
        test_mask  = self.subject_ids == subj
        train_mask = ~test_mask

        X_train, X_test = self.X[train_mask], self.X[test_mask]
        y_train, y_test = self.y[train_mask], self.y[test_mask]
        X_train, y_train, X_val, y_val, X_test, y_test = self._preprocess_split(
            X_train, y_train, X_test, y_test, validation_ratio=self.validation_ratio,
            groups_train=self._groups(train_mask), groups_test=self._groups(test_mask),
            train_index=np.flatnonzero(train_mask),
        )

        score, y_pred, y_true, fit_info = execute_run(
            model=        self.model,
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
        return 'cross-subject LOSO'
