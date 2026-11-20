# tests/evaluation/test_split_groups.py
"""The evaluators give the split steps each trial's subject and session, and check every split's declared shape."""
import dataclasses

import numpy as np
import pytest

from src.augmentation.random_crop import RandomCropAugmentation
from src.evaluation.evaluators import (CrossSubjectEvaluator, IntraSubjectFixedEvaluator, IntraSubjectKFoldEvaluator,
                                       LeaveOneSessionOutEvaluator, SessionSplitEvaluator)
from src.preprocessing.base_preprocessor import BasePreprocessor
from src.data.data_specs import DataSpecs
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.preprocessing.per_subject_pipeline import SplitPipeline


def _data():
    """Subject 1 has sessions 0, 1 and 2, subject 2 sessions 0 and 1; 12 trials each."""
    rng = np.random.default_rng(0)
    sessions = np.array(['0'] * 12 + ['1'] * 12 + ['2'] * 12 + ['0'] * 12 + ['1'] * 12)
    X = rng.standard_normal((len(sessions), 3, 64)).astype(np.float32)
    y = np.array(['a', 'b'] * (len(sessions) // 2))
    subjects = np.array([1] * 36 + [2] * 24)
    return X, y, subjects, sessions


def _model():
    specs = DataSpecs(n_channels=3, n_classes=2, n_times=64, sfreq=64.0)
    return EncoderClassifierWrapper(HjorthEncoder(specs=specs, hparams=HjorthHParams()),
                                    PipelineClassifier(classifier=SVMClassifier()))


class _Capture(BasePreprocessor):
    """Records the trial indices (kept in X[:, 0, 0]) and the groups of every split it sees."""

    def __init__(self, sink):
        self.sink = sink

    def fit(self, X):
        return self

    def transform(self, X):
        return X

    def __call__(self, X_train, y_train, X_val, y_val, X_test, y_test, groups=None):
        self.sink.append((X_train, X_val, X_test, groups))
        return X_train, y_train, X_val, y_val, X_test, y_test


class _DropLastChannel(BasePreprocessor):
    def __init__(self, declare: bool = True):
        self.declare = declare

    def fit(self, X):
        return self

    def transform(self, X):
        return X[:, :-1]

    def output_specs(self, specs):
        return dataclasses.replace(specs, n_channels=specs.n_channels - 1) if self.declare else specs


@pytest.mark.parametrize('evaluator_cls, kwargs', [
    (IntraSubjectFixedEvaluator, {'test_ratio': 0.25, 'validation_ratio': 0.25}),
    (IntraSubjectKFoldEvaluator, {'n_splits': 2, 'validation_ratio': 0.25}),
    (SessionSplitEvaluator, {'validation_ratio': 0.25}),
    (LeaveOneSessionOutEvaluator, {'validation_ratio': 0.25}),
    (CrossSubjectEvaluator, {'validation_ratio': 0.25}),
])
def test_every_trial_arrives_with_its_subject_and_session(evaluator_cls, kwargs):
    X, y, subjects, sessions = _data()
    X[:, 0, 0] = np.arange(len(X))
    sink = []
    evaluator_cls(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions,
                  split_preprocessor=SplitPipeline([_Capture(sink)]), **kwargs).run()
    assert sink
    for X_train, X_val, X_test, groups in sink:
        for X_split, g in ((X_train, groups.train), (X_val, groups.val), (X_test, groups.test)):
            index = X_split[:, 0, 0].astype(int)
            assert list(g) == [f'{s}/{t}' for s, t in zip(subjects[index], sessions[index])]


class TestDeclaredShapes:
    def _split(self, steps):
        X, y, subjects, sessions = _data()
        evaluator = IntraSubjectFixedEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions,
                                               split_preprocessor=SplitPipeline(steps), validation_ratio=0.25)
        return evaluator._preprocess_split(X[:30], y[:30], X[30:], y[30:], validation_ratio=0.25,
                                          train_index=np.arange(30))

    def test_a_crop_after_a_step_that_drops_a_channel(self):
        steps = [_DropLastChannel(), RandomCropAugmentation(48)]
        X_train, _, X_val, _, X_test, _ = self._split(steps)
        assert X_train.shape[1:] == X_val.shape[1:] == X_test.shape[1:] == (2, 64)       # every split stays whole
        network = SplitPipeline(steps).output_specs(DataSpecs(n_channels=3, n_classes=2, n_times=64, sfreq=64.0))
        assert (network.n_channels, network.n_times) == (2, 48)

    def test_a_wrong_declaration_names_the_split(self):
        with pytest.raises(RuntimeError, match='for the training trials'):
            self._split([_DropLastChannel(declare=False)])
