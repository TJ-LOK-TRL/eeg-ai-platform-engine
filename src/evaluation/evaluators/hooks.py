# src/evaluation/evaluators/hooks.py
from abc import ABC

from src.evaluation.results import EvaluationResult, SubjectResult


class EvaluationHook(ABC):
    def on_subject_start(self, subject_id: int, subj_idx: int, n_subjects: int) -> None:
        pass

    def on_subject_end(self, subject_id: int, result: SubjectResult) -> None:
        pass

    def on_fold_end(self, subject_id: int, fold: int, n_folds: int, result: SubjectResult) -> None:
        pass

    def on_run_end(self, result: EvaluationResult) -> None:
        pass


class PrintProgressHook(EvaluationHook):
    def on_subject_start(self, subject_id: int, subj_idx: int, n_subjects: int) -> None:
        print(f'  Subject {subj_idx + 1}/{n_subjects}...', flush=True)
