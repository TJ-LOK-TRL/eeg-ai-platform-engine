# tests/benchmark/test_config.py
"""Tests for BenchmarkConfig, DatasetEntry and ModelEntry."""

from unittest.mock import MagicMock

import pytest

from src.benchmark.config import BenchmarkConfig, DatasetEntry, ModelEntry
from src.benchmark.parallel_config import ResourceKind

from ._helpers import fixed_split


def _entry(name: str) -> DatasetEntry:
    return DatasetEntry(name=name, dataset=MagicMock(), preprocessing=MagicMock())


def _model(name: str, datasets=None) -> ModelEntry:
    return ModelEntry(name=name, model=MagicMock(), datasets=datasets)


def _config(**kwargs) -> BenchmarkConfig:
    defaults = dict(name='bench', datasets=[_entry('DS1')], models=[_model('M1')], evaluation=fixed_split())
    defaults.update(kwargs)
    return BenchmarkConfig(**defaults)


class TestBenchmarkConfig:
    @pytest.mark.parametrize('field', ['datasets', 'models', 'seeds'])
    def test_empty_lists_raise(self, field):
        with pytest.raises(ValueError, match=field):
            _config(**{field: []})

    def test_names_must_be_unique(self):
        with pytest.raises(ValueError, match='repeated'):
            _config(datasets=[_entry('DS1'), _entry('DS1')])
        with pytest.raises(ValueError, match='repeated'):
            _config(models=[_model('M1'), _model('M1')])

    def test_defaults(self):
        cfg = _config()
        assert cfg.seeds == [42] and cfg.skip_errors and cfg.parallel is None
        assert _model('M').resource == ResourceKind.CPU and _model('M').split is None

    def test_combinations_and_runs(self):
        cfg = _config(datasets=[_entry('DS1'), _entry('DS2')], models=[_model('M1'), _model('M2'), _model('M3')],
                      seeds=[42, 43])
        assert cfg.n_combinations() == 6 and cfg.n_total_runs() == 12

    def test_summary_names_the_benchmark_and_its_evaluation(self):
        summary = _config(evaluation=fixed_split(test_ratio=0.3)).summary()
        assert 'bench' in summary and 'IntraSubjectFixedEvaluator(test_ratio=0.3)' in summary

    # ── dataset restriction ────────────────────────────────────────────────

    def test_models_for_returns_all_when_no_restriction(self):
        cfg = _config(models=[_model('M1'), _model('M2')])
        assert [m.name for m in cfg.models_for('DS1')] == ['M1', 'M2']

    def test_models_for_restricts_to_the_datasets_listed(self):
        cfg = _config(datasets=[_entry('DS1'), _entry('DS2'), _entry('DS3')],
                      models=[_model('M1', datasets=['DS1', 'DS3']), _model('M2')])
        assert [m.name for m in cfg.models_for('DS1')] == ['M1', 'M2']
        assert [m.name for m in cfg.models_for('DS2')] == ['M2']
        # DS1 and DS3: M1 + M2, DS2: M2 only -> 5, not the flat 3x2 = 6
        assert cfg.n_combinations() == 5

    def test_summary_lists_dataset_restricted_models(self):
        summary = _config(models=[_model('M1', datasets=['DS1'])]).summary()
        assert "M1: only ['DS1']" in summary
