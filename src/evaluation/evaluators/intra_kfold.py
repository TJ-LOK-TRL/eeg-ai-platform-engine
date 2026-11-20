# src/evaluation/evaluators/intra_kfold.py
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, List, Optional

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.evaluation.evaluators.base import BaseEvaluator
from src.evaluation.evaluators.execution import execute_run
from src.evaluation.results import EvaluationType, SplitType, SubjectResult


@dataclass
class IntraSubjectKFoldEvaluator(BaseEvaluator):
    evaluation_type: ClassVar[EvaluationType] = EvaluationType.INTRA_SUBJECT
    split_type:      ClassVar[SplitType]      = SplitType.KFOLD

    n_splits:         int   = 5
    validation_ratio: float = 0.2

    def _run_subject(self, subj: int, _subj_idx: int, _n_subjects: int) -> Optional[SubjectResult]:
        mask           = self.subject_ids == subj
        X_subj, y_subj = self.X[mask], self.y[mask]
        skf            = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        fold_scores: List[float] = []
        folds:       List[dict]  = []
        all_y_true:  List        = []
        all_y_pred:  List        = []

        g_subj = self._groups(mask)
        i_subj = np.flatnonzero(mask)
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_subj, y_subj)):
            X_train, y_train, X_val, y_val, X_test, y_test = self._preprocess_split(
                X_subj[train_idx], y_subj[train_idx],
                X_subj[test_idx],  y_subj[test_idx],
                validation_ratio=self.validation_ratio,
                groups_train=g_subj[train_idx], groups_test=g_subj[test_idx],
                train_index=i_subj[train_idx],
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
            folds.append({'fold': fold, 'accuracy': score, 'fit_info': fit_info})
            if len(y_pred) > 0:
                all_y_true.extend(y_true.tolist())
                all_y_pred.extend(y_pred.tolist())
                fold_result = SubjectResult(
                    subject_id= subj,
                    y_true=     y_true.tolist(),
                    y_pred=     y_pred.tolist(),
                    accuracy=   score,
                )
                for hook in self.hooks:
                    hook.on_fold_end(subj, fold, self.n_splits, fold_result)
            # free this fold's arrays before the next fold builds its own (sliding windows can
            # make X_train tens of GB)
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
        return f'intra-subject {self.n_splits}-fold CV (seed={self.random_state})'
