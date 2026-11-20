# tests/benchmark/test_callbacks.py
"""
Tests for the BenchmarkRunner callback system (src/benchmark/callbacks.py).

Covers the six lifecycle events (benchmark/dataset/combination x start/end)
in both execution paths:
  - sequential: callbacks invoked directly, in-process
  - parallel (CPU pool via joblib): combination_start/end are emitted from
    worker processes and relayed to the main process through a
    multiprocessing Manager Queue (QueueEventEmitter -> QueueListener)

Also covers three behaviors that are easy to get wrong when wiring
callbacks into an existing, cache-aware, multi-process runner:
  - a cache hit still fires on_combination_end (it's not just "ran a fresh
    evaluation" - it's "this combination is done")
  - a callback that raises is warned about and does not abort the run
  - skip_errors=False fires on_combination_end (with the failed result)
    *before* the exception propagates out of run(), not instead of it
"""

from __future__ import annotations

from typing import List, Tuple

import pytest

from src.benchmark.callbacks import BenchmarkCallback
from src.benchmark.config import BenchmarkConfig, ModelEntry
from src.benchmark.parallel_config import ParallelConfig
from src.benchmark.results import CombinationResult
from src.benchmark.runner import BenchmarkRunner
from src.evaluation.evaluators.intra_fixed import IntraSubjectFixedEvaluator
from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.models.classifiers.svm_classifier import SVMClassifier
from src.models.encoders.hjorth_encoder import HjorthEncoder, HjorthHParams
from src.models.wrappers.encoder_classifier_wrapper import EncoderClassifierWrapper
from src.preprocessing.pipelines import TrialPipeline

from ._helpers import dummy_entry, fixed_split


def _classical_model(name: str) -> ModelEntry:
    return ModelEntry(name, lambda specs: EncoderClassifierWrapper(
        encoder=HjorthEncoder(specs=specs, hparams=HjorthHParams()),
        classifier=PipelineClassifier(classifier=SVMClassifier(), param_grid={}),
    ))


def _make_config(tmp_path, models, callbacks, **overrides) -> BenchmarkConfig:
    kwargs = dict(
        name='callback_test',
        datasets=[dummy_entry()],
        models=models,
        evaluation=fixed_split(test_ratio=0.3, validation_ratio=0.0),
        output_dir=str(tmp_path / 'bench_out'),
        seeds=[42],
        verbose=0,
        callbacks=callbacks,
    )
    kwargs.update(overrides)
    return BenchmarkConfig(**kwargs)


class _Recorder(BenchmarkCallback):
    """Records every event fired, in arrival order, as (name, *args) tuples."""

    def __init__(self) -> None:
        self.events: List[Tuple] = []

    def on_benchmark_start(self, config: BenchmarkConfig) -> None:
        self.events.append(('benchmark_start', config.name))

    def on_benchmark_end(self, result) -> None:
        self.events.append(('benchmark_end', len(result.combinations)))

    def on_dataset_start(self, dataset_name: str) -> None:
        self.events.append(('dataset_start', dataset_name))

    def on_dataset_end(self, dataset_name: str) -> None:
        self.events.append(('dataset_end', dataset_name))

    def on_combination_start(self, dataset_name: str, model_name: str, seed: int) -> None:
        self.events.append(('combination_start', dataset_name, model_name, seed))

    def on_combination_end(self, result: CombinationResult) -> None:
        self.events.append(('combination_end', result))

    def names(self) -> List[str]:
        return [e[0] for e in self.events]

    def of(self, event_name: str) -> List[Tuple]:
        return [e for e in self.events if e[0] == event_name]


class TestSequentialCallbacks:
    def test_fires_all_events_in_order(self, tmp_path):
        rec = _Recorder()
        models = [_classical_model('A'), _classical_model('B')]
        config = _make_config(tmp_path, models, [rec])

        result = BenchmarkRunner(config).run()

        assert rec.names() == [
            'benchmark_start',
            'dataset_start',
            'combination_start', 'combination_end',
            'combination_start', 'combination_end',
            'dataset_end',
            'benchmark_end',
        ]
        assert rec.events[0] == ('benchmark_start', 'callback_test')
        assert rec.events[-1] == ('benchmark_end', len(result.combinations))

        starts = rec.of('combination_start')
        assert {(ds, m, s) for _, ds, m, s in starts} == {('Dummy', 'A', 42), ('Dummy', 'B', 42)}

        ends = rec.of('combination_end')
        assert len(ends) == 2
        for _, combo in ends:
            assert not combo.failed

    def test_no_callbacks_configured_is_unaffected(self, tmp_path):
        """Default callbacks=[] must behave exactly like before this feature
        existed - no crash, no extra state, normal result."""
        config = _make_config(tmp_path, [_classical_model('A')], [])
        result = BenchmarkRunner(config).run()
        assert len(result.combinations) == 1
        assert not result.combinations[0].failed


class TestParallelCallbacks:
    def test_fires_all_events_via_queue(self, tmp_path):
        """Combination events are emitted inside joblib worker processes and
        must be relayed back to the main process through the Manager Queue."""
        rec = _Recorder()
        models = [_classical_model('A'), _classical_model('B')]
        config = _make_config(
            tmp_path, models, [rec],
            parallel=ParallelConfig(gpu_ids=[], cpu_workers=2),
        )

        result = BenchmarkRunner(config).run()

        # Order of A vs B is not guaranteed across worker processes, but the
        # dataset/benchmark brackets and per-combination pairing must hold.
        assert rec.names()[0] == 'benchmark_start'
        assert rec.names()[1] == 'dataset_start'
        assert rec.names()[-2] == 'dataset_end'
        assert rec.names()[-1] == 'benchmark_end'
        assert rec.names().count('combination_start') == 2
        assert rec.names().count('combination_end') == 2

        # dataset_end must only fire after every combination_end for that
        # dataset has already been replayed through the dispatcher - the
        # queue listener is restarted (and fully drained) per dataset
        # specifically to guarantee this in parallel mode.
        dataset_end_index = rec.names().index('dataset_end')
        assert rec.names()[:dataset_end_index].count('combination_end') == 2

        for _, combo in rec.of('combination_end'):
            assert not combo.failed
        assert len(result.combinations) == 2

    def test_no_callbacks_configured_skips_manager(self, tmp_path, monkeypatch):
        """With no callbacks, _create_event_queue_if_needed must return
        (None, None) and no multiprocessing.Manager should be spun up at all."""
        import src.benchmark.runner as runner_module

        def boom(*a, **kw):
            raise AssertionError('multiprocessing.Manager() must not be created without callbacks')

        monkeypatch.setattr(runner_module.multiprocessing, 'Manager', boom)

        config = _make_config(
            tmp_path, [_classical_model('A')], [],
            parallel=ParallelConfig(gpu_ids=[], cpu_workers=1),
        )
        result = BenchmarkRunner(config).run()
        assert len(result.combinations) == 1


class TestCacheHitCallbacks:
    def test_combination_end_fires_on_cache_hit(self, tmp_path):
        models = [_classical_model('A')]

        BenchmarkRunner(_make_config(tmp_path, models, [])).run()  # populate cache

        rec = _Recorder()
        result = BenchmarkRunner(_make_config(tmp_path, models, [rec])).run()

        ends = rec.of('combination_end')
        assert len(ends) == 1
        assert not ends[0][1].failed
        assert ends[0][1].accuracy_mean == pytest.approx(result.combinations[0].accuracy_mean)


class TestCallbackErrorHandling:
    def test_broken_callback_warns_and_does_not_abort_run(self, tmp_path):
        class Broken(BenchmarkCallback):
            def on_combination_end(self, result: CombinationResult) -> None:
                raise ValueError('boom from callback')

        config = _make_config(tmp_path, [_classical_model('A')], [Broken()])

        with pytest.warns(UserWarning, match='boom from callback'):
            result = BenchmarkRunner(config).run()

        assert len(result.combinations) == 1
        assert not result.combinations[0].failed


class TestSkipErrorsFalse:
    def test_combination_end_fires_before_exception_propagates(self, tmp_path, monkeypatch):
        def boom(self):
            raise RuntimeError('synthetic evaluator failure')

        monkeypatch.setattr(IntraSubjectFixedEvaluator, 'run', boom)

        rec = _Recorder()
        config = _make_config(
            tmp_path, [_classical_model('A')], [rec],
            skip_errors=False,
        )

        with pytest.raises(RuntimeError, match='synthetic evaluator failure'):
            BenchmarkRunner(config).run()

        ends = rec.of('combination_end')
        assert len(ends) == 1
        assert ends[0][1].failed
        assert 'synthetic evaluator failure' in ends[0][1].error
        # benchmark_end never fires - the exception aborted the run.
        assert 'benchmark_end' not in rec.names()


class TestDatasetLoadFailure:
    def test_dataset_start_end_still_paired_on_load_failure(self, tmp_path, monkeypatch):
        def boom(self, dataset):
            raise RuntimeError('synthetic dataset load failure')

        monkeypatch.setattr(TrialPipeline, 'load', boom)

        rec = _Recorder()
        config = _make_config(tmp_path, [_classical_model('A')], [rec])

        result = BenchmarkRunner(config).run()

        assert rec.names() == ['benchmark_start', 'dataset_start', 'dataset_end', 'benchmark_end']
        # The synthetic failed combos are built directly by run(), bypassing
        # _run_combination entirely - so no combination_start/end fire for
        # them. This test documents that current, intentional asymmetry.
        assert len(result.combinations) == 1
        assert result.combinations[0].failed
