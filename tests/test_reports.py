# tests/test_reports.py
"""
Tests for generate_report().

Strategy: run a tiny IntraSubjectFixedEvaluator (HjorthEncoder + LDA, 2 subjects,
2 classes, 32 trials) once per module via module-scoped fixtures, then
assert the expected files exist and have reasonable content.
"""

import numpy as np
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators import IntraSubjectFixedEvaluator
from src.evaluation.reporting import generate_report
from src.evaluation.results import EvaluationResult, EvaluationType, SplitType
from src.models.classifiers.lda_classifier import LDAClassifier
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper

# ── shared dummy data ─────────────────────────────────────────────────────────

_SPECS   = DataSpecs(n_channels=4, n_classes=2, n_times=128, sfreq=128.0)
_rng     = np.random.default_rng(99)
_X       = _rng.standard_normal((32, 4, 128)).astype(np.float32)
_Y       = np.array(['left', 'right'] * 16)
_SIDS    = np.array([1] * 16 + [2] * 16)


def _mock_dataset():
    ds = MagicMock()
    ds.name = 'MockDataset'
    ds.paradigm = 'motor_imagery'
    ds.dataset_info = {
        'n_subjects':        2,
        'n_classes':         2,
        'n_channels':        4,
        'sfreq':             128.0,
        'trials_per_subject': 16,
    }
    return ds


# ── module-scoped fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope='module')
def _model():
    return EncoderClassifierWrapper(
        encoder=HjorthEncoder(_SPECS, HjorthHParams()),
        classifier=LDAClassifier(),
    )


@pytest.fixture(scope='module')
def _result(_model):
    return IntraSubjectFixedEvaluator(
        model=_model,
        X=_X, y=_Y, subject_ids=_SIDS,
        test_ratio=0.25,
        validation_ratio=0.0,
    ).run()


@pytest.fixture(scope='module')
def _study_dir(tmp_path_factory, _result, _model):
    """Run generate_report once and return the study output dir."""
    base = tmp_path_factory.mktemp('reports')
    generate_report(
        study_name='test_study',
        result=_result,
        dataset=_mock_dataset(),
        model=_model,
        output_dir=str(base),
    )
    return base / 'test_study'


# ── evaluator result sanity ────────────────────────────────────────────────────

class TestEvaluatorResult:
    def test_result_has_two_subjects(self, _result):
        assert len(_result.per_subject) == 2

    def test_accuracy_between_0_and_1(self, _result):
        assert 0.0 <= _result.accuracy_mean <= 1.0

    def test_per_subject_results_populated(self, _result):
        assert len(_result.per_subject_results) == 2

    def test_evaluation_type(self, _result):
        assert _result.evaluation == EvaluationType.INTRA_SUBJECT

    def test_split_type(self, _result):
        assert _result.split_type == SplitType.FIXED

    def test_y_pred_within_known_classes(self, _result):
        for subj_res in _result.per_subject_results.values():
            assert set(subj_res.y_pred).issubset({'left', 'right'})


# ── generate_report: file creation ────────────────────────────────────────────

class TestReportFiles:
    def test_tables_dir_created(self, _study_dir):
        assert (_study_dir / 'tables').is_dir()

    def test_figures_dir_created(self, _study_dir):
        assert (_study_dir / 'figures').is_dir()

    def test_per_subject_csv_created(self, _study_dir):
        csv_files = list((_study_dir / 'tables').glob('*_results.csv'))
        assert len(csv_files) >= 1

    def test_summary_csv_created(self, _study_dir):
        assert (_study_dir / 'tables' / 'summary_all_models.csv').exists()

    def test_confusion_matrix_figure_created(self, _study_dir):
        png_files = list((_study_dir / 'figures').glob('*_confusion_matrix.png'))
        assert len(png_files) == 1

    def test_markdown_report_created(self, _study_dir):
        md_files = list(_study_dir.glob('*.md'))
        assert len(md_files) == 1

    def test_markdown_contains_dataset_name(self, _study_dir):
        md_files = list(_study_dir.glob('*.md'))
        content = md_files[0].read_text()
        assert 'MockDataset' in content

    def test_markdown_contains_model_name(self, _study_dir):
        md_files = list(_study_dir.glob('*.md'))
        content = md_files[0].read_text()
        assert 'LDAClassifier' in content

    def test_summary_csv_has_accuracy_column(self, _study_dir):
        summary = pd.read_csv(_study_dir / 'tables' / 'summary_all_models.csv')
        assert 'accuracy' in summary.columns

    def test_summary_csv_has_dataset_column(self, _study_dir):
        summary = pd.read_csv(_study_dir / 'tables' / 'summary_all_models.csv')
        assert 'dataset' in summary.columns
        assert 'MockDataset' in summary['dataset'].values

    def test_summary_csv_accuracy_is_valid(self, _study_dir):
        summary = pd.read_csv(_study_dir / 'tables' / 'summary_all_models.csv')
        acc = summary['accuracy'].iloc[-1]
        assert 0.0 <= acc <= 1.0


# ── generate_report: error handling ───────────────────────────────────────────

class TestReportErrors:
    def test_empty_per_subject_results_raises(self, _model, tmp_path):
        empty_result = EvaluationResult(
            evaluation=    EvaluationType.INTRA_SUBJECT,
            split_type=    SplitType.FIXED,
            accuracy_mean= 0.5,
            accuracy_std=  0.0,
            per_subject_results={},  # empty!
        )
        with pytest.raises(RuntimeError):
            generate_report(
                study_name='fail_study',
                result=empty_result,
                dataset=_mock_dataset(),
                model=_model,
                output_dir=str(tmp_path),
            )
