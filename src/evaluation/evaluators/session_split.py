# src/evaluation/evaluators/session_split.py
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, List, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.evaluation.evaluators.base import BaseEvaluator
from src.evaluation.evaluators.execution import execute_run
from src.evaluation.results import EvaluationType, SplitType, SubjectResult


def sessions_in_order(session_ids: np.ndarray) -> List[str]:
    """The distinct sessions of these trials in the order they first appear: datasets return their
    recordings session by session, in the order they were recorded."""
    return list(dict.fromkeys(session_ids.tolist()))


@dataclass
class SessionSplitEvaluator(BaseEvaluator):
    """
    One split per subject by session: test on test_sessions, train on train_sessions. Without
    test_sessions the test is each subject's last session; without train_sessions the training
    uses every other session of the subject.
    """
    evaluation_type: ClassVar[EvaluationType] = EvaluationType.INTRA_SUBJECT
    split_type:      ClassVar[SplitType]      = SplitType.SESSION

    train_sessions:   Optional[List[str]] = None
    test_sessions:    Optional[List[str]] = None
    validation_ratio: float               = 0.2
    apply_scaling:    bool                = False

    def _run_subject(self, subj: int, _subj_idx: int, _n_subjects: int) -> Optional[SubjectResult]:
        subj_mask  = self.subject_ids == subj
        sessions   = sessions_in_order(self.session_ids[subj_mask])
        test       = self.test_sessions if self.test_sessions is not None else sessions[-1:]
        train      = (self.train_sessions if self.train_sessions is not None
                      else [s for s in sessions if s not in test])
        train_mask = subj_mask & np.isin(self.session_ids, train)
        test_mask  = subj_mask & np.isin(self.session_ids, test)

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            print(f'    Skipping subject {subj} - missing session data', flush=True)
            return None

        X_train, X_test = self.X[train_mask], self.X[test_mask]
        y_train, y_test = self.y[train_mask], self.y[test_mask]
        X_train, y_train, X_val, y_val, X_test, y_test = self._preprocess_split(
            X_train, y_train, X_test, y_test, validation_ratio=self.validation_ratio,
            groups_train=self._groups(train_mask), groups_test=self._groups(test_mask),
            train_index=np.flatnonzero(train_mask),
        )

        if self.apply_scaling:
            n_trials, n_ch, n_t = X_train.shape
            scaler  = StandardScaler()
            X_train = scaler.fit_transform(X_train.reshape(n_trials, -1)).reshape(n_trials, n_ch, n_t)
            nt      = X_test.shape[0]
            X_test  = scaler.transform(X_test.reshape(nt, -1)).reshape(nt, n_ch, n_t)
            if X_val is not None:
                nv    = X_val.shape[0]
                X_val = scaler.transform(X_val.reshape(nv, -1)).reshape(nv, n_ch, n_t)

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
        train = '+'.join(self.train_sessions) if self.train_sessions is not None else 'the other sessions'
        test  = '+'.join(self.test_sessions) if self.test_sessions is not None else 'the last session'
        return f'session split ({train} -> {test})'
