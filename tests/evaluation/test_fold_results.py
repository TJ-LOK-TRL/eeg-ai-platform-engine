# tests/evaluation/test_fold_results.py
"""Per-fold results: accuracy and the model's fit_info, stored and serialised."""
import numpy as np

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators.intra_fixed import IntraSubjectFixedEvaluator
from src.evaluation.evaluators.intra_kfold import IntraSubjectKFoldEvaluator
from src.evaluation.results import SubjectResult
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.csp_encoder import CSPEncoder, CSPHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper


def _data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 4, 64))
    y = np.array(['a', 'b'] * 40)
    X[y == 'a', 0] *= 3.0
    return X, y, np.repeat([1, 2], 40)


def _model(grid):
    encoder = CSPEncoder(DataSpecs(n_channels=4, n_classes=2, n_times=64, sfreq=64.0), CSPHParams(n_components=2))
    return EncoderClassifierWrapper(encoder, PipelineClassifier(classifier=SVMClassifier(), param_grid=grid, n_jobs=1))


def test_kfold_stores_each_folds_choice():
    X, y, subjects = _data()
    result = IntraSubjectKFoldEvaluator(model=_model({'clf__C': [0.01, 100.0]}), X=X, y=y, subject_ids=subjects,
                                        n_splits=3, validation_ratio=0.0).run()
    for subject in result.per_subject_results.values():
        assert [f['fold'] for f in subject.folds] == [0, 1, 2]
        assert all(f['fit_info']['chosen']['clf__C'] in (0.01, 100.0) for f in subject.folds)
        assert np.isclose(np.mean([f['accuracy'] for f in subject.folds]), subject.accuracy)


def test_models_without_a_search_store_an_empty_fit_info():
    X, y, subjects = _data()
    result = IntraSubjectFixedEvaluator(model=_model(None), X=X, y=y, subject_ids=subjects, validation_ratio=0.0).run()
    assert all(s.folds == [{'fold': 0, 'accuracy': s.accuracy, 'fit_info': {}}] for s in result.per_subject_results.values())


def test_encoders_have_an_empty_fit_info_by_default():
    X, y, _ = _data()
    encoder = _model(None).encoder
    encoder.fit(X, y)
    assert encoder.fit_info() == {}


def test_serialisation_keeps_folds_and_reads_old_results():
    folds = [{'fold': 0, 'accuracy': 0.5, 'fit_info': {'chosen': {'clf__C': 1.0}, 'inner_score': 0.6}}]
    result = SubjectResult(subject_id=1, y_true=['a'], y_pred=['a'], accuracy=1.0, folds=folds)
    assert SubjectResult.from_dict(result.to_dict()) == result
    old = {'subject_id': 1, 'y_true': ['a'], 'y_pred': ['b'], 'accuracy': 0.0}
    assert SubjectResult.from_dict(old).folds == [] and 'folds' not in SubjectResult.from_dict(old).to_dict()
