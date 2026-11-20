# src/evaluation/evaluators/__init__.py
"""
Evaluator classes for the EEG framework.

Each evaluator encapsulates model, data, and evaluation protocol in a
single dataclass. Use .run() to execute and .fingerprint() for caching.

Available evaluators:

    IntraSubjectKFoldEvaluator   — stratified K-Fold per subject
    IntraSubjectFixedEvaluator   — single fixed split per subject (multi-seed)
    CrossSubjectEvaluator        — Leave-One-Subject-Out (LOSO)
    SessionSplitEvaluator        — one split by session (default: test on each subject's last)
    LeaveOneSessionOutEvaluator  — each session is the test once

Example:
    from src.evaluation.evaluators import IntraSubjectFixedEvaluator

    evaluator = IntraSubjectFixedEvaluator(
        model=model, X=X, y=y, subject_ids=ids, random_state=42
    )
    result = evaluator.run()
    key    = evaluator.fingerprint()   # for ContentAddressedCache / BenchmarkCache
"""

from src.evaluation.evaluators.base import BaseEvaluator
from src.evaluation.evaluators.cross_subject import CrossSubjectEvaluator
from src.evaluation.evaluators.holdout_split import (BlockHoldout, HoldoutSplit, HoldoutTrials, LastTrialsHoldout,
                                                    RandomHoldout)
from src.evaluation.evaluators.hooks import EvaluationHook, PrintProgressHook
from src.evaluation.evaluators.intra_fixed import IntraSubjectFixedEvaluator
from src.evaluation.evaluators.intra_kfold import IntraSubjectKFoldEvaluator
from src.evaluation.evaluators.leave_one_session_out import LeaveOneSessionOutEvaluator
from src.evaluation.evaluators.session_split import SessionSplitEvaluator

__all__ = [
    'BaseEvaluator',
    'BlockHoldout',
    'CrossSubjectEvaluator',
    'EvaluationHook',
    'HoldoutSplit',
    'HoldoutTrials',
    'IntraSubjectFixedEvaluator',
    'IntraSubjectKFoldEvaluator',
    'LastTrialsHoldout',
    'LeaveOneSessionOutEvaluator',
    'PrintProgressHook',
    'RandomHoldout',
    'SessionSplitEvaluator',
]
