# src/evaluation/evaluators/leave_one_session_out.py
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, List, Optional

import numpy as np

from src.evaluation.evaluators.base import BaseEvaluator
from src.evaluation.evaluators.execution import execute_run
from src.evaluation.evaluators.session_split import sessions_in_order
from src.evaluation.results import EvaluationType, SplitType, SubjectResult


@dataclass
class LeaveOneSessionOutEvaluator(BaseEvaluator):
    """
    Cross-session evaluation per subject: each session of the subject is the test once, with the
    model trained on the subject's other sessions. Each fold records its test session; subjects
    with a single session are skipped.
    """
    evaluation_type: ClassVar[EvaluationType] = EvaluationType.INTRA_SUBJECT
    split_type:      ClassVar[SplitType]      = SplitType.LEAVE_ONE_SESSION_OUT

    validation_ratio: float      = 0.2

    def _run_subject(self, subj: int, _subj_idx: int, _n_subjects: int) -> Optional[SubjectResult]:
        subj_mask = self.subject_ids == subj
        sessions  = sessions_in_order(self.session_ids[subj_mask])
        if len(sessions) < 2:
            print(f'    Skipping subject {subj} - a single session', flush=True)
            return None

        fold_scores: List[float] = []
        folds:       List[dict]  = []
        all_y_true:  List        = []
        all_y_pred:  List        = []

        for fold, test_session in enumerate(sessions):
            test_mask  = subj_mask & (self.session_ids == test_session)
            train_mask = subj_mask & ~test_mask
            X_train, y_train, X_val, y_val, X_test, y_test = self._preprocess_split(
                self.X[train_mask], self.y[train_mask], self.X[test_mask], self.y[test_mask],
                validation_ratio=self.validation_ratio,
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
            fold_scores.append(score)
            folds.append({'fold': fold, 'test_session': test_session, 'accuracy': score, 'fit_info': fit_info})
            if len(y_pred) > 0:
                all_y_true.extend(y_true.tolist())
                all_y_pred.extend(y_pred.tolist())
                fold_result = SubjectResult(subject_id=subj, y_true=y_true.tolist(), y_pred=y_pred.tolist(),
                                            accuracy=score)
                for hook in self.hooks:
                    hook.on_fold_end(subj, fold, len(sessions), fold_result)
            del X_train, y_train, X_val, y_val, X_test, y_test

        if not all_y_true:
            return None
        return SubjectResult(
            subject_id= subj,
            y_true=     all_y_true,
            y_pred=     all_y_pred,
            accuracy=   float(np.mean(fold_scores)),
            folds=      folds,
        )

    def describe(self) -> str:
        return 'leave-one-session-out'
