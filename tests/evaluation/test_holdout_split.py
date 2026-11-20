# tests/evaluation/test_holdout_split.py
"""
Which trials are held out, to validate (every evaluator's validation_split) or to test (the fixed
intra-subject split's test_split): a random fraction, stratified or not, or the last trials of each
subject (and class).
"""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.evaluation.evaluators import (BlockHoldout, CrossSubjectEvaluator, HoldoutTrials, IntraSubjectFixedEvaluator, IntraSubjectKFoldEvaluator,
                                       LastTrialsHoldout, LeaveOneSessionOutEvaluator, RandomHoldout,
                                       SessionSplitEvaluator)
from src.data.data_specs import DataSpecs
from src.evaluation.yaml.loader import EvaluationYamlLoader
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.preprocessing.base_preprocessor import BasePreprocessor
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.registry.object_checker import ConfigValidationError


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
    """Records every split it sees; the trial's position in the dataset is kept in X[:, 0, 0]."""

    def __init__(self, sink):
        self.sink = sink

    def fit(self, X):
        return self

    def transform(self, X):
        return X

    def __call__(self, X_train, y_train, X_val, y_val, X_test, y_test, groups=None):
        self.sink.append((X_train, X_val, X_test, groups))
        return X_train, y_train, X_val, y_val, X_test, y_test


EVALUATORS = [
    (IntraSubjectFixedEvaluator, {'test_ratio': 0.25}),
    (IntraSubjectKFoldEvaluator, {'n_splits': 2}),
    (SessionSplitEvaluator, {}),
    (LeaveOneSessionOutEvaluator, {}),
    (CrossSubjectEvaluator, {}),
]


def _splits(evaluator_cls, kwargs, validation_split):
    """(training, validation) dataset positions of every run."""
    X, y, subjects, sessions = _data()
    X[:, 0, 0] = np.arange(len(X))
    sink = []
    evaluator_cls(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions, validation_ratio=0.25,
                  validation_split=validation_split, split_preprocessor=SplitPipeline([_Capture(sink)]), **kwargs).run()
    assert sink
    return [(X_train[:, 0, 0].astype(int), X_val[:, 0, 0].astype(int)) for X_train, X_val, _, _ in sink]


def test_random_is_the_split_it_was():
    X, y, subjects, sessions = _data()
    order = np.random.default_rng(1).permutation(40)
    evaluator = IntraSubjectFixedEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    groups = evaluator._groups(order)
    X_train, y_train, X_val, y_val, _, _ = evaluator._preprocess_split(
        X[order], y[order], X[40:], y[40:], validation_ratio=0.25, groups_train=groups, train_index=order)
    before = train_test_split(X[order], y[order], test_size=0.25, stratify=y[order], random_state=42)
    for now, then in zip((X_train, X_val, y_train, y_val), before):
        assert np.array_equal(now, then)


def test_unstratified_random_is_train_test_split_without_stratify():
    X, y, subjects, sessions = _data()
    order = np.random.default_rng(1).permutation(40)
    evaluator = IntraSubjectFixedEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions,
                                           random_state=1, validation_split=RandomHoldout(stratify=False))
    X_train, y_train, X_val, y_val, _, _ = evaluator._preprocess_split(
        X[order], y[order], X[40:], y[40:], validation_ratio=0.25, groups_train=evaluator._groups(order),
        train_index=order)
    before = train_test_split(X[order], y[order], test_size=0.25, random_state=1)
    for now, then in zip((X_train, X_val, y_train, y_val), before):
        assert np.array_equal(now, then)


@pytest.mark.parametrize('stratify', [True, False])
def test_the_fixed_test_split_is_train_test_split(stratify):
    """Each subject's test trials are those of train_test_split on its trials, stratified or not."""
    X, y, subjects, sessions = _data()
    X[:, 0, 0] = np.arange(len(X))
    sink = []
    IntraSubjectFixedEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions, test_ratio=0.25,
                               validation_ratio=0.0, test_split=RandomHoldout(stratify=stratify), random_state=1,
                               split_preprocessor=SplitPipeline([_Capture(sink)])).run()
    for subject, (_, _, X_test, _) in zip(np.unique(subjects), sink):
        mask = subjects == subject
        _, expected = train_test_split(np.flatnonzero(mask), test_size=0.25, random_state=1,
                                       stratify=y[mask] if stratify else None)
        assert np.array_equal(X_test[:, 0, 0].astype(int), expected)


@pytest.mark.parametrize('per_class', [False, True])
def test_the_fixed_test_split_can_be_the_last_trials(per_class):
    """A chronological test: each subject's last trials (of each class), the rest trains."""
    X, y, subjects, sessions = _data()
    X[:, 0, 0] = np.arange(len(X))
    sink = []
    IntraSubjectFixedEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions, test_ratio=0.25,
                               validation_ratio=0.0, test_split=LastTrialsHoldout(per_class=per_class),
                               split_preprocessor=SplitPipeline([_Capture(sink)])).run()
    for subject, (X_train, _, X_test, _) in zip(np.unique(subjects), sink):
        expected = []
        for cls in (np.unique(y) if per_class else [None]):
            group = np.flatnonzero((subjects == subject) & ((y == cls) if cls is not None else True))
            expected.extend(group[len(group) - round(0.25 * len(group)):])
        assert np.array_equal(X_test[:, 0, 0].astype(int), np.sort(expected))
        assert not set(X_train[:, 0, 0].astype(int)) & set(expected)


@pytest.mark.parametrize('evaluator_cls, kwargs', EVALUATORS)
@pytest.mark.parametrize('per_class', [False, True])
def test_the_last_trials_of_each_subject_in_recording_order(evaluator_cls, kwargs, per_class):
    _, y, subjects, _ = _data()
    for train, val in _splits(evaluator_cls, kwargs, LastTrialsHoldout(per_class=per_class)):
        everything = np.sort(np.concatenate([train, val]))
        keys = list(zip(subjects[everything], y[everything] if per_class else [None] * len(everything)))
        expected = []
        for key in dict.fromkeys(keys):
            group = everything[[k == key for k in keys]]
            expected.extend(group[len(group) - round(0.25 * len(group)):])
        assert sorted(val) == sorted(expected)


def test_the_random_split_differs_from_the_last_trials():
    random = _splits(SessionSplitEvaluator, {}, RandomHoldout())
    last = _splits(SessionSplitEvaluator, {}, LastTrialsHoldout())
    assert any(set(a[1]) != set(b[1]) for a, b in zip(random, last))


def test_fingerprint_and_yaml():
    X, y, subjects, sessions = _data()
    config, = EvaluationYamlLoader.build({'evaluation': {'SessionSplitEvaluator': {
        'validation_ratio': 0.2, 'validation_split': {'LastTrialsHoldout': {'per_class': True}}}}})
    evaluator = config.build(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    assert evaluator.validation_split == LastTrialsHoldout(per_class=True)
    default = SessionSplitEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    assert default.validation_split == RandomHoldout() and default.fingerprint() != evaluator.fingerprint()
    with pytest.raises(ConfigValidationError, match='validation_split'):
        EvaluationYamlLoader.build({'evaluation': {'SessionSplitEvaluator': {
            'validation_split': {'RandomCropAugmentation': {'window_size': 10}}}}})

    config, = EvaluationYamlLoader.build({'evaluation': {'IntraSubjectFixedEvaluator': {
        'test_split': {'RandomHoldout': {'stratify': False}}}}})
    fixed = config.build(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    assert fixed.test_split == RandomHoldout(stratify=False)
    default = IntraSubjectFixedEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    assert default.test_split == RandomHoldout() and default.fingerprint() != fixed.fingerprint()
    assert 'stratify=False' in fixed.describe() and 'by' not in default.describe()
    with pytest.raises(ConfigValidationError, match='test_split'):
        EvaluationYamlLoader.build({'evaluation': {'IntraSubjectFixedEvaluator': {
            'test_split': {'SVMClassifier': {}}}}})


def test_a_validation_needs_the_trials_positions():
    X, y, subjects, sessions = _data()
    evaluator = SessionSplitEvaluator(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    with pytest.raises(ValueError, match='train_index'):
        evaluator._preprocess_split(X[:30], y[:30], X[30:], y[30:], validation_ratio=0.25)


# ── BlockHoldout ─────────────────────────────────────────────────────────────

def _bci_session(n_subjects=2, seed=0):
    """288 trials per subject, 72 per class, in a shuffled recording order."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([rng.permutation(np.repeat(np.arange(4), 72)) for _ in range(n_subjects)])
    subjects = np.repeat(np.arange(1, n_subjects + 1), 288)
    return HoldoutTrials(y=y, subjects=subjects, sessions=np.full(len(y), ''), order=rng.permutation(len(y)) + 1000)


@pytest.mark.parametrize('per_class', [False, True])
def test_the_last_block_of_three_is_the_last_third(per_class):
    trials = _bci_session()
    block = BlockHoldout(n_blocks=3, block=-1, per_class=per_class).split(trials, 1 / 3, 42)
    last = LastTrialsHoldout(per_class=per_class).split(trials, 1 / 3, 42)
    assert all(np.array_equal(a, b) for a, b in zip(block, last))


@pytest.mark.parametrize('per_class', [False, True])
def test_the_blocks_are_contiguous_and_cover_every_trial_once(per_class):
    trials = _bci_session()
    held_out = [BlockHoldout(block=b, per_class=per_class).split(trials, 1 / 3, 42)[1] for b in range(3)]
    assert np.array_equal(np.sort(np.concatenate(held_out)), np.arange(len(trials.y)))
    for subject in (1, 2):
        for cls in (range(4) if per_class else [None]):
            group = np.flatnonzero((trials.subjects == subject) & ((trials.y == cls) if cls is not None else True))
            ranks = {i: r for r, i in enumerate(group[np.argsort(trials.order[group])])}
            for b, held in enumerate(held_out):
                positions = sorted(ranks[i] for i in held if i in ranks)
                size = len(group) // 3
                assert positions == list(range(b * size, (b + 1) * size))


def test_uneven_blocks_and_negative_indices():
    trials = HoldoutTrials(y=np.zeros(10), subjects=np.ones(10), sessions=np.full(10, ''), order=np.arange(10))
    sizes = [len(BlockHoldout(block=b).split(trials, 0.3, 42)[1]) for b in range(3)]
    assert sizes == [4, 3, 3]
    for b in range(3):
        assert np.array_equal(BlockHoldout(block=b - 3).split(trials, 0.3, 42)[1],
                              BlockHoldout(block=b).split(trials, 0.3, 42)[1])


@pytest.mark.parametrize('kwargs', [{'block': 3}, {'block': -4}, {'n_blocks': 1, 'block': 0}, {'block': True},
                                    {'n_blocks': 3.0}])
def test_a_block_must_exist(kwargs):
    with pytest.raises(ValueError):
        BlockHoldout(**kwargs)


def test_an_evaluator_validates_on_the_first_block():
    _, y, subjects, _ = _data()
    for train, val in _splits(SessionSplitEvaluator, {}, BlockHoldout(block=0)):
        everything = np.sort(np.concatenate([train, val]))
        expected = []
        for subject in np.unique(subjects[everything]):
            group = everything[subjects[everything] == subject]
            expected.extend(np.array_split(group, 3)[0])
        assert sorted(val) == sorted(expected)


def test_block_holdout_in_yaml():
    X, y, subjects, sessions = _data()
    config, = EvaluationYamlLoader.build({'evaluation': {'SessionSplitEvaluator': {
        'validation_ratio': 0.3, 'validation_split': {'BlockHoldout': {'block': 0}}}}})
    evaluator = config.build(model=_model(), X=X, y=y, subject_ids=subjects, session_ids=sessions)
    assert evaluator.validation_split == BlockHoldout(n_blocks=3, block=0)
