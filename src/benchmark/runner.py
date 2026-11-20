# src/benchmark/runner.py
"""
BenchmarkRunner — executes the NxM dataset x model cartesian product.

Responsibilities:
  - Iterate the datasets, loading each one's trials through its TrialPipeline
  - Build each model for the specs it receives (its dataset's, after the split steps)
  - Build the evaluator from the benchmark's EvaluationConfig and run it
  - Check / write BenchmarkCache before/after each run
  - Collect CombinationResult and aggregate into BenchmarkResult
"""

from __future__ import annotations

import gc
import multiprocessing
import threading
import time
import traceback
from multiprocessing.managers import SyncManager
from typing import List, Optional, Tuple

import numpy as np
import torch

from src.benchmark.cache import BenchmarkCache
from src.benchmark.callbacks import (
    CallbackDispatcher,
    CombinationEventEmitter,
    EventQueue,
    QueueEventEmitter,
    QueueListener,
)
from src.benchmark.config import BenchmarkConfig, DatasetEntry, ModelEntry
from src.benchmark.parallel_config import ResourceKind
from src.benchmark.results import BenchmarkResult, CombinationResult
from src.data.trial_set import TrialSet
from src.evaluation.results import EvaluationResult, EvaluationType, SplitType
from src.experiments.experiment import model_input_specs
from src.models.wrappers.lazy_model import LazyModel
from src.preprocessing.base_split_step import BaseSplitStep
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.yaml.loader import PreprocessingConfig
from src.utils.setup_seed import set_global_seed
from src.utils.torch_utils import cuda_empty_cache


class BenchmarkRunner:
    """
    Executes a BenchmarkConfig and returns a BenchmarkResult.

    Usage:
        runner = BenchmarkRunner(config)
        result = runner.run()
        result.print_summary()
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        cache:  Optional[BenchmarkCache] = None,
    ) -> None:
        self.config = config
        self.cache  = cache or BenchmarkCache(
            cache_dir=f'{config.output_dir}/.cache',
            enabled=True,
        )
        self._dispatcher = CallbackDispatcher(config.callbacks)

    def run(self) -> BenchmarkResult:
        cfg = self.config

        if cfg.verbose >= 1:
            print('\n' + '=' * 60)
            print(cfg.summary())
            print('=' * 60 + '\n')

        benchmark_result = BenchmarkResult(benchmark_name=cfg.name)
        self._dispatcher.emit_benchmark_start(cfg)
        total = cfg.n_total_runs()
        done  = 0

        manager, event_queue = self._create_event_queue_if_needed()
        try:
            for entry in sorted(cfg.datasets, key=_estimated_bytes):
                self._dispatcher.emit_dataset_start(entry.name)

                try:
                    trials = entry.preprocessing.trials.load(entry.dataset)
                    if cfg.verbose >= 1:
                        print(
                            f'\nDataset: {entry.name}'
                            f'  X={trials.X.shape}  subjects={len(np.unique(trials.subjects))}'
                            f'  classes={len(np.unique(trials.y))}',
                            flush=True,
                        )
                except Exception as e:
                    print(f'  [ERROR] Failed to load {entry.name}: {e}')
                    if cfg.verbose >= 2:
                        traceback.print_exc()
                    for _seed in cfg.seeds:
                        for model in cfg.models_for(entry.name):
                            done += 1
                            combo = _failed_combo(entry.name, model.name, cfg.evaluation.describe(),
                                                  'Dataset load failed', seed=_seed)
                            benchmark_result.add(combo)
                            _log_progress(done, total, combo, cfg.verbose)
                    self._dispatcher.emit_dataset_end(entry.name)
                    continue

                gc.collect()
                if cfg.parallel is not None:
                    # A fresh listener per dataset (sharing the one queue/manager
                    # for the whole run): stop() drains the queue and joins the
                    # thread, so every combination_start/end this dataset's
                    # worker processes emitted is guaranteed replayed through
                    # self._dispatcher before dataset_end fires below - without
                    # this, dataset_end could race ahead of the last few
                    # combination_end callbacks still sitting in the queue.
                    listener = self._start_listener_if_needed(event_queue)
                    try:
                        done = self._run_dataset_parallel(entry, trials, benchmark_result, done, total, event_queue)
                    finally:
                        if listener is not None:
                            listener.stop()
                else:
                    done = self._run_dataset_sequential(entry, trials, benchmark_result, done, total)

                del trials
                gc.collect()
                self._dispatcher.emit_dataset_end(entry.name)
        finally:
            if manager is not None:
                manager.shutdown()

        if cfg.verbose >= 1:
            print()
            benchmark_result.print_summary()
            if self.cache.enabled:
                stats = self.cache.stats()
                print(f'\nCache: {stats["total_entries"]} entries in {self.cache.cache_dir}')

        self._dispatcher.emit_benchmark_end(benchmark_result)
        return benchmark_result

    def _create_event_queue_if_needed(self) -> Tuple[Optional[SyncManager], Optional[EventQueue]]:
        """
        Only when running in parallel with callbacks attached: create the
        Manager (and its Queue) that relays combination_start/end events
        from joblib worker processes back to this (main) process. One
        Manager per run() call, reused across datasets. None/None when not
        needed - zero overhead otherwise.
        """
        if self.config.parallel is None or not self.config.callbacks:
            return None, None
        manager     = multiprocessing.Manager()
        event_queue = manager.Queue()
        return manager, event_queue

    def _start_listener_if_needed(self, event_queue: Optional[EventQueue]) -> Optional[QueueListener]:
        if event_queue is None:
            return None
        listener = QueueListener(event_queue, self._dispatcher)
        listener.start()
        return listener

    def _run_dataset_sequential(
        self,
        entry:            DatasetEntry,
        trials:           TrialSet,
        benchmark_result: BenchmarkResult,
        done:             int,
        total:            int,
    ) -> int:
        """Runs every (seed, model) combination for this dataset one at a time."""
        cfg        = self.config
        multi_seed = len(cfg.seeds) > 1

        for seed in cfg.seeds:
            # seed_cuda=False: this call is always immediately superseded by
            # _run_combination's own set_global_seed() below, per model, in
            # this same process/seed - so its own CUDA seeding never has a
            # chance to matter either way (see setup_seed.py).
            set_global_seed(seed, seed_cuda=False)
            if cfg.verbose >= 1 and multi_seed:
                print(f'\n  [Seed {seed}]', flush=True)

            for model in cfg.models_for(entry.name):
                done  += 1
                combo  = self._run_combination(
                    entry=  entry,
                    trials= trials,
                    model=  model,
                    seed=   seed,
                )
                benchmark_result.add(combo)
                _log_progress(done, total, combo, cfg.verbose)

        return done

    def _run_dataset_parallel(
        self,
        entry:            DatasetEntry,
        trials:           TrialSet,
        benchmark_result: BenchmarkResult,
        done:             int,
        total:            int,
        event_queue:      Optional[EventQueue] = None,
    ) -> int:
        """
        Runs every (seed, model) combination for this dataset split across two
        pools that execute at the same time: one NN model per GPU (resource_kind
        == GPU), and cfg.parallel.cpu_workers classical models at a time
        (resource_kind == CPU, default 1). They run concurrently because they
        compete for different machine resources — GPU pool on a background
        thread, CPU pool on the calling thread.
        """
        from joblib import Parallel, delayed

        cfg = self.config
        par = cfg.parallel

        gpu_combos: List[Tuple[int, ModelEntry]] = []
        cpu_combos: List[Tuple[int, ModelEntry]] = []
        for seed in cfg.seeds:
            for model in cfg.models_for(entry.name):
                target = gpu_combos if model.resource == ResourceKind.GPU else cpu_combos
                target.append((seed, model))

        gpu_ids = par.resolved_gpu_ids()
        gpu_results: List[CombinationResult] = []
        cpu_results: List[CombinationResult] = []
        gpu_pool_error: List[BaseException] = []

        def run_gpu_pool() -> None:
            # Runs on a background thread (see gpu_thread below) - an
            # uncaught exception here would otherwise just print a
            # traceback and be silently swallowed, letting the run finish
            # "successfully" without its GPU combinations. Capture it and
            # re-raise on the calling thread after join().
            try:
                if not gpu_combos:
                    return
                if not gpu_ids:
                    raise RuntimeError(
                        f'{len(gpu_combos)} GPU-kind model combination(s) to run but no GPU '
                        f'is available (parallel.gpu_ids is empty and torch.cuda.device_count() '
                        f'== 0). Run on a machine with a GPU, set parallel.gpu_ids explicitly, '
                        f'or move these models to the CPU pool.'
                    )
                n_jobs = max(1, min(len(gpu_ids), len(gpu_combos)))
                gpu_results.extend(Parallel(
                    n_jobs=n_jobs,
                    prefer='processes',
                    max_nbytes=None,
                )(
                    delayed(self._run_combination_gpu)(
                        gpu_id=      gpu_ids[i % len(gpu_ids)],
                        entry=       entry,
                        trials=      trials,
                        model=       model,
                        seed=        seed,
                        event_queue= event_queue,
                    )
                    for i, (seed, model) in enumerate(gpu_combos)
                ))
            except BaseException as e:
                gpu_pool_error.append(e)

        def run_cpu_pool() -> None:
            if not cpu_combos:
                return
            n_jobs = max(1, min(par.cpu_workers, len(cpu_combos)))
            emitter = QueueEventEmitter(event_queue) if event_queue is not None else None
            cpu_results.extend(Parallel(n_jobs=n_jobs, prefer='processes')(
                delayed(self._run_combination)(
                    entry=   entry,
                    trials=  trials,
                    model=   model,
                    seed=    seed,
                    emitter= emitter,
                )
                for seed, model in cpu_combos
            ))

        gpu_thread = threading.Thread(target=run_gpu_pool)
        gpu_thread.start()
        run_cpu_pool()
        gpu_thread.join()

        if gpu_pool_error:
            raise gpu_pool_error[0]

        for combo in gpu_results + cpu_results:
            done += 1
            benchmark_result.add(combo)
            _log_progress(done, total, combo, cfg.verbose)

        return done

    def _run_combination_gpu(
        self,
        gpu_id:      int,
        entry:       DatasetEntry,
        trials:      TrialSet,
        model:       ModelEntry,
        seed:        int,
        event_queue: Optional[EventQueue] = None,
    ) -> CombinationResult:
        """
        Pins this worker process to gpu_id before instantiating the model.
        NNWrapper's default device ('cuda', no explicit index) resolves against
        torch.cuda.current_device() at each .to(device) call rather than at
        construction time, so setting the current device here routes the model
        onto the right GPU without any change to nn_wrapper.py.
        """
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)
        emitter = QueueEventEmitter(event_queue) if event_queue is not None else None
        return self._run_combination(
            entry=   entry,
            trials=  trials,
            model=   model,
            seed=    seed,
            emitter= emitter,
        )

    def _run_combination(
        self,
        entry:   DatasetEntry,
        trials:  TrialSet,
        model:   ModelEntry,
        seed:    int,
        emitter: Optional[CombinationEventEmitter] = None,
    ) -> CombinationResult:
        # None on the direct (sequential / same-process) call path, where
        # self._dispatcher (built in __init__) already invokes callbacks
        # in-process. In parallel mode, callers pass a QueueEventEmitter
        # that relays events to the main process instead.
        emitter     = emitter or self._dispatcher
        eval_method = self.config.evaluation.describe()

        if self.config.verbose >= 1:
            print(f'  +-- {model.name} x {entry.name} [{eval_method}]', flush=True)

        emitter.emit_combination_start(entry.name, model.name, seed)

        # seed_cuda only for GPU-bound (neural) models - classical models
        # never read torch's CUDA RNG state, so seeding it for them is
        # pure dead weight (see setup_seed.py).
        set_global_seed(seed, seed_cuda=model.resource == ResourceKind.GPU)

        # The model's split steps (e.g. sliding windows for DeepConvNet) run after the dataset's.
        split = _joined(entry.preprocessing.split, model.split)
        specs = model_input_specs(entry.dataset, PreprocessingConfig(trials=entry.preprocessing.trials, split=split))
        lazy  = LazyModel(model_name=model.name, factory=model.model)
        lazy.instantiate(specs)

        evaluator = self.config.evaluation.build(
            model=              lazy,
            X=                  trials.X,
            y=                  trials.y,
            subject_ids=        trials.subjects,
            session_ids=        trials.sessions,
            split_preprocessor= split,
        )

        cache_key = self.cache.make_key(
            evaluator=    evaluator,
            dataset_name= entry.name,
            global_seed=  seed,
        )
        cached: Optional[CombinationResult] = self.cache.load(cache_key, model_name=model.name)
        if cached is not None:
            if self.config.verbose >= 1:
                print(
                    f'  |   -> {cached.accuracy_mean:.3f} +/- {cached.accuracy_std:.3f}'
                    f' [from cache]',
                    flush=True,
                )
            emitter.emit_combination_end(cached)
            return cached

        try:
            t0          = time.time()
            eval_result = evaluator.run()
            elapsed     = time.time() - t0

            if self.config.verbose >= 1:
                print(
                    f'  |   -> {eval_result.accuracy_mean:.3f} +/- {eval_result.accuracy_std:.3f}'
                    f' ({elapsed:.1f}s)',
                    flush=True,
                )

            combo = CombinationResult(
                dataset_name= entry.name,
                model_name=   model.name,
                eval_method=  eval_method,
                result=       eval_result,
                seed=         seed,
            )
            self.cache.save(cache_key, combo, model_name=model.name)
            emitter.emit_combination_end(combo)
            return combo

        except Exception as e:
            msg = str(e)
            print(f'  |   [ERROR] {msg}', flush=True)
            if self.config.verbose >= 2:
                traceback.print_exc()
            failed = _failed_combo(entry.name, model.name, eval_method, msg)
            emitter.emit_combination_end(failed)
            if not self.config.skip_errors:
                raise
            return failed

        finally:
            cuda_empty_cache()
            gc.collect()
            if self.config.verbose >= 2:
                print('  |   [CUDA] cache cleared', flush=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def _joined(dataset_split: Optional[BaseSplitStep], model_split: Optional[BaseSplitStep]) -> Optional[BaseSplitStep]:
    """The dataset's split steps followed by the model's."""
    if dataset_split is None or model_split is None:
        return dataset_split if model_split is None else model_split
    return SplitPipeline([dataset_split, model_split])


def _estimated_bytes(entry: DatasetEntry) -> int:
    """Rough float32 size of the dataset's trials, known without loading them: smaller datasets run first."""
    try:
        specs = entry.preprocessing.trials.specs(entry.dataset)
    except Exception:  # noqa: BLE001 - the load reports the problem
        return 0
    return specs.n_channels * specs.n_times * len(entry.dataset.subjects) * 4


def _failed_combo(
    dataset_name: str,
    model_name:   str,
    eval_method:  str,
    error:        str,
    seed:         int = 0,
) -> CombinationResult:
    return CombinationResult(
        dataset_name= dataset_name,
        model_name=   model_name,
        eval_method=  eval_method,
        result=       EvaluationResult(
            evaluation=    EvaluationType.INTRA_SUBJECT,
            split_type=    SplitType.NONE,
            accuracy_mean= float('nan'),
            accuracy_std=  float('nan'),
        ),
        error= error,
        seed=  seed,
    )


def _log_progress(done: int, total: int, combo: CombinationResult, verbose: int) -> None:
    if verbose >= 1:
        pct    = done / total * 100
        status = 'x' if combo.failed else 'v'
        print(f'  {status} [{done}/{total} {pct:.0f}%]', flush=True)