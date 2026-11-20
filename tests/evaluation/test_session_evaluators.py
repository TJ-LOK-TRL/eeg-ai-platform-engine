# tests/evaluation/test_session_evaluators.py
"""SessionSplitEvaluator and LeaveOneSessionOutEvaluator: which sessions train and which test."""
import numpy as np

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators import LeaveOneSessionOutEvaluator, SessionSplitEvaluator
from src.evaluation.results import SplitType
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper

N_PER_SESSION = 12


def _data():
    """Subject 1 has sessions 0, 1, 2 (in recording order); subject 2 only session 0."""
    rng = np.random.default_rng(0)
    sessions = ['0'] * N_PER_SESSION + ['1'] * N_PER_SESSION + ['2'] * N_PER_SESSION + ['0'] * N_PER_SESSION
    n = len(sessions)
    X = rng.standard_normal((n, 3, 64)).astype(np.float32)
    y = np.array(['a', 'b'] * (n // 2))
    subjects = np.array([1] * 3 * N_PER_SESSION + [2] * N_PER_SESSION)
    return X, y, subjects, np.array(sessions)


def _model():
    specs = DataSpecs(n_channels=3, n_classes=2, n_times=64, sfreq=64.0)
    return EncoderClassifierWrapper(HjorthEncoder(specs=specs, hparams=HjorthHParams()),
                                    PipelineClassifier(classifier=SVMClassifier()))


class TestSessionSplit:
    def test_without_names_tests_on_each_subjects_last_session(self):
        X, y, subjects, sessions = _data()
        result = SessionSplitEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions,
                                       validation_ratio=0.0).run()
        assert list(result.per_subject) == [1]                      # subject 2 has a single session
        assert len(result.per_subject_results[1].y_true) == N_PER_SESSION
        assert result.split_type == SplitType.SESSION

    def test_named_sessions(self):
        X, y, subjects, sessions = _data()
        evaluator = SessionSplitEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions,
                                          test_sessions=['1'], validation_ratio=0.0)
        result = evaluator.run()
        assert len(result.per_subject_results[1].y_true) == N_PER_SESSION
        assert evaluator.describe() == 'session split (the other sessions -> 1)'


class TestLeaveOneSessionOut:
    def test_each_session_is_the_test_once(self):
        X, y, subjects, sessions = _data()
        result = LeaveOneSessionOutEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions,
                                             validation_ratio=0.0).run()
        assert list(result.per_subject) == [1]
        folds = result.per_subject_results[1].folds
        assert [f['test_session'] for f in folds] == ['0', '1', '2']
        assert len(result.per_subject_results[1].y_true) == 3 * N_PER_SESSION
        assert result.split_type == SplitType.LEAVE_ONE_SESSION_OUT
