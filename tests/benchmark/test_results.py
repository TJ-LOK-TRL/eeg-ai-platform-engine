# tests/benchmark/test_results.py
"""Tests for CombinationResult and BenchmarkResult."""

import pytest

from src.benchmark.results import BenchmarkResult, CombinationResult
from src.evaluation.results import EvaluationResult, EvaluationType, SplitType


# ── fixtures ──────────────────────────────────────────────────────────────────

def _eval_result(mean: float = 0.80, std: float = 0.05) -> EvaluationResult:
    return EvaluationResult(
        evaluation=    EvaluationType.INTRA_SUBJECT,
        split_type=    SplitType.FIXED,
        accuracy_mean= mean,
        accuracy_std=  std,
        per_subject=   {1: mean, 2: mean - std},
    )


def _combo(
    dataset: str  = 'DS1',
    model: str    = 'CSP+LDA',
    method: str   = 'intra_subject_fixed_split',
    mean: float   = 0.80,
    error: str    = None,
) -> CombinationResult:
    return CombinationResult(
        dataset_name= dataset,
        model_name=   model,
        eval_method=  method,
        result=       _eval_result(mean),
        error=        error,
    )


# ── CombinationResult ─────────────────────────────────────────────────────────

class TestCombinationResult:
    def test_failed_false_when_no_error(self):
        assert not _combo().failed

    def test_failed_true_when_error_set(self):
        assert _combo(error='timeout').failed

    def test_accuracy_mean_delegates_to_result(self):
        assert _combo(mean=0.75).accuracy_mean == pytest.approx(0.75)

    def test_accuracy_std_delegates_to_result(self):
        c = _combo()
        assert c.accuracy_std == pytest.approx(0.05)

    def test_per_subject_delegates_to_result(self):
        c = _combo()
        assert isinstance(c.per_subject, dict)
        assert len(c.per_subject) == 2

    def test_has_predictions_false_without_per_subject_results(self):
        assert not _combo().has_predictions

    def test_to_dict_round_trip(self):
        original = _combo(dataset='BCIComp', model='SVM', mean=0.85)
        restored = CombinationResult.from_dict(original.to_dict())
        assert restored.dataset_name  == original.dataset_name
        assert restored.model_name    == original.model_name
        assert restored.eval_method   == original.eval_method
        assert restored.accuracy_mean == pytest.approx(original.accuracy_mean)

    def test_to_dict_round_trip_with_error(self):
        original = _combo(error='OOM')
        restored = CombinationResult.from_dict(original.to_dict())
        assert restored.error == 'OOM'
        assert restored.failed

    def test_to_row_ok_status(self):
        row = _combo(mean=0.8).to_row()
        assert row['status'] == 'OK'
        assert row['accuracy_mean'] == pytest.approx(0.8, abs=1e-3)

    def test_to_row_error_status(self):
        row = _combo(error='timeout').to_row()
        assert row['status'] == 'ERROR'
        import math
        assert math.isnan(row['accuracy_mean'])

    def test_to_row_has_required_keys(self):
        row = _combo().to_row()
        for key in ('dataset', 'model', 'accuracy_mean', 'accuracy_std',
                    'eval_method', 'has_predictions', 'status', 'error'):
            assert key in row


# ── BenchmarkResult ───────────────────────────────────────────────────────────

class TestBenchmarkResult:
    def _build(self) -> BenchmarkResult:
        br = BenchmarkResult(benchmark_name='test_bench')
        br.add(_combo(dataset='DS1', model='CSP',  mean=0.80))
        br.add(_combo(dataset='DS1', model='SVM',  mean=0.85))
        br.add(_combo(dataset='DS2', model='CSP',  mean=0.70))
        br.add(_combo(dataset='DS2', model='SVM',  mean=0.75, error='timeout'))
        return br

    def test_datasets_sorted(self):
        br = self._build()
        assert br.datasets() == ['DS1', 'DS2']

    def test_models_sorted(self):
        br = self._build()
        assert br.models() == ['CSP', 'SVM']

    def test_by_dataset_filters_correctly(self):
        br = self._build()
        results = br.by_dataset('DS1')
        assert len(results) == 2
        assert all(r.dataset_name == 'DS1' for r in results)

    def test_by_model_filters_correctly(self):
        br = self._build()
        results = br.by_model('CSP')
        assert len(results) == 2
        assert all(r.model_name == 'CSP' for r in results)

    def test_get_returns_correct_combination(self):
        br = self._build()
        r = br.get('DS1', 'SVM')
        assert r is not None
        assert r.accuracy_mean == pytest.approx(0.85)

    def test_get_returns_none_for_missing(self):
        br = self._build()
        assert br.get('DS1', 'XGBoost') is None

    def test_successful_excludes_failed(self):
        br = self._build()
        ok = br.successful()
        assert all(not r.failed for r in ok)
        assert len(ok) == 3

    def test_failed_includes_only_errors(self):
        br = self._build()
        errs = br.failed()
        assert len(errs) == 1
        assert errs[0].error == 'timeout'

    def test_accuracy_table_contains_all_combos(self):
        br = self._build()
        table = br.accuracy_table()
        assert 'DS1' in table and 'DS2' in table
        assert 'CSP' in table['DS1'] and 'SVM' in table['DS1']

    def test_accuracy_table_error_shows_error(self):
        br = self._build()
        assert br.accuracy_table()['DS2']['SVM'] == 'ERROR'

    def test_accuracy_table_missing_combo_shows_dash(self):
        br = BenchmarkResult(benchmark_name='x')
        br.add(_combo(dataset='DS1', model='CSP'))
        br.add(_combo(dataset='DS2', model='SVM'))
        table = br.accuracy_table()
        assert table['DS1']['SVM'] == '-'
        assert table['DS2']['CSP'] == '-'

    def test_summary_lines_contains_name(self):
        br = self._build()
        lines = br.summary_lines()
        assert any('test_bench' in line for line in lines)

    def test_summary_lines_shows_totals(self):
        br = self._build()
        lines = br.summary_lines()
        assert any('4' in line for line in lines)  # Total: 4

    def test_empty_benchmark_datasets_empty(self):
        br = BenchmarkResult(benchmark_name='empty')
        assert br.datasets() == []
        assert br.models() == []
        assert br.successful() == []
