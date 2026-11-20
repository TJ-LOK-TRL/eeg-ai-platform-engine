# tests/benchmark/test_cache.py
"""
Tests for BenchmarkCache's write_index / load_all / rebuild_index, the
pieces that make a cache_dir shared by several concurrent processes (e.g.
one BenchmarkRunner per SLURM node, all pointed at the same output_dir) safe
to use and mergeable afterwards.

index.json itself is never consulted by load()/load_all() - only by
list_entries()/stats()/print_index() for human inspection - so disabling it
during concurrent writes cannot affect correctness, only that inspection.
"""

from __future__ import annotations

from src.benchmark.cache import BenchmarkCache
from src.benchmark.results import CombinationResult
from src.cache.content_addressed import ContentCacheKey
from src.evaluation.results import EvaluationResult, EvaluationType, SplitType


def _make_combo(dataset_name: str, model_name: str, seed: int, accuracy: float) -> CombinationResult:
    return CombinationResult(
        dataset_name=dataset_name,
        model_name=model_name,
        eval_method='intra-subject fixed split',
        result=EvaluationResult(
            evaluation=EvaluationType.INTRA_SUBJECT,
            split_type=SplitType.FIXED,
            accuracy_mean=accuracy,
            accuracy_std=0.01,
        ),
        seed=seed,
    )


def _key(dataset_name: str, model_name: str, seed: int) -> ContentCacheKey:
    return ContentCacheKey(dataset_name=dataset_name, eval_params=f'params-{model_name}', global_seed=seed)


class TestWriteIndexToggle:
    def test_write_index_true_creates_index_json(self, tmp_path):
        cache = BenchmarkCache(cache_dir=tmp_path, write_index=True)
        cache.save(_key('DS1', 'M1', 42), _make_combo('DS1', 'M1', 42, 0.8), model_name='M1')
        assert (tmp_path / 'index.json').exists()

    def test_write_index_false_skips_index_json(self, tmp_path):
        cache = BenchmarkCache(cache_dir=tmp_path, write_index=False)
        cache.save(_key('DS1', 'M1', 42), _make_combo('DS1', 'M1', 42, 0.8), model_name='M1')
        assert not (tmp_path / 'index.json').exists()
        result_files = [p for p in tmp_path.glob('*.json') if p.name != 'index.json']
        assert len(result_files) == 1

    def test_load_and_stats_work_without_index(self, tmp_path):
        cache = BenchmarkCache(cache_dir=tmp_path, write_index=False)
        key   = _key('DS1', 'M1', 42)
        cache.save(key, _make_combo('DS1', 'M1', 42, 0.8), model_name='M1')

        loaded = cache.load(key, model_name='M1')
        assert loaded is not None
        assert loaded.accuracy_mean == 0.8
        assert cache.stats()['total_entries'] == 1


class TestMultiProcessMergeSimulation:
    """Simulates N processes (e.g. one per SLURM node) writing to the same
    cache_dir with write_index=False, then a single merge step reading
    everything back from disk afterwards."""

    def test_load_all_reconstructs_every_combination(self, tmp_path):
        cache_node1 = BenchmarkCache(cache_dir=tmp_path, write_index=False)
        cache_node1.save(_key('DS1', 'M1', 42), _make_combo('DS1', 'M1', 42, 0.7), model_name='M1')
        cache_node1.save(_key('DS1', 'M2', 42), _make_combo('DS1', 'M2', 42, 0.75), model_name='M2')

        cache_node2 = BenchmarkCache(cache_dir=tmp_path, write_index=False)
        cache_node2.save(_key('DS2', 'M1', 42), _make_combo('DS2', 'M1', 42, 0.6), model_name='M1')
        cache_node2.save(_key('DS2', 'M2', 42), _make_combo('DS2', 'M2', 42, 0.65), model_name='M2')

        merger  = BenchmarkCache(cache_dir=tmp_path, write_index=False)
        results = merger.load_all()

        assert len(results) == 4
        pairs = {(r.dataset_name, r.model_name) for r in results}
        assert pairs == {('DS1', 'M1'), ('DS1', 'M2'), ('DS2', 'M1'), ('DS2', 'M2')}

    def test_rebuild_index_matches_result_files(self, tmp_path):
        cache = BenchmarkCache(cache_dir=tmp_path, write_index=False)
        cache.save(_key('DS1', 'M1', 42), _make_combo('DS1', 'M1', 42, 0.7), model_name='M1')
        cache.save(_key('DS2', 'M1', 42), _make_combo('DS2', 'M1', 42, 0.6), model_name='M1')

        assert not (tmp_path / 'index.json').exists()
        cache.rebuild_index()
        assert (tmp_path / 'index.json').exists()

        entries = cache.list_entries()
        assert len(entries) == 2
        assert {e['dataset'] for e in entries.values()} == {'DS1', 'DS2'}
