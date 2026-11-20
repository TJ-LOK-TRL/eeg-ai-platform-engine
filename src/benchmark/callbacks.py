# src/benchmark/callbacks.py
"""
BenchmarkCallback — observer hooks for the BenchmarkRunner lifecycle.

Six events, all optional to override (default is no-op):
    on_benchmark_start(config)    / on_benchmark_end(result)
    on_dataset_start(name)        / on_dataset_end(name)
    on_combination_start(ds, model, seed) / on_combination_end(result)

Usage:
    class Progress(BenchmarkCallback):
        def on_combination_end(self, result):
            print(f'{result.dataset_name}/{result.model_name}: done')

    config = BenchmarkConfig(..., callbacks=[Progress()])

Parallel mode (BenchmarkConfig.parallel set) runs combinations in separate
joblib worker processes. Callbacks are always invoked in the main process —
never inside a worker — so they can safely touch shared state (a progress
bar, a log file, an open network connection). Combination start/end events
from workers are relayed to the main process via a multiprocessing Manager
Queue drained by a background thread (see QueueListener); a listener is
only started when both `parallel` and `callbacks` are set, so runs with no
callbacks pay zero overhead. Because BenchmarkConfig (including its
`callbacks` list) is already pickled to workers today for other reasons,
callback objects still need to be picklable even though their methods are
never called there.
"""

from __future__ import annotations

import threading
import warnings
from typing import TYPE_CHECKING, List, Optional, Protocol, Tuple

if TYPE_CHECKING:
    from src.benchmark.config import BenchmarkConfig
    from src.benchmark.results import BenchmarkResult, CombinationResult

# ('combination_start', (dataset_name, model_name, seed)) or
# ('combination_end', (CombinationResult,)); None is the shutdown sentinel.
BenchmarkEvent = Tuple[str, tuple]


class EventQueue(Protocol):
    """
    Structural type for the multiprocessing.Manager().Queue() proxy passed
    between joblib worker processes and QueueListener. Typed narrowly to
    just put/get since that proxy has no importable static type.
    """

    def put(self, item: Optional[BenchmarkEvent]) -> None: ...

    def get(self) -> Optional[BenchmarkEvent]: ...


class CombinationEventEmitter(Protocol):
    """
    Shared interface of CallbackDispatcher and QueueEventEmitter — the two
    things BenchmarkRunner._run_combination can receive as `emitter`.
    Whichever one is passed, only combination_start/end are needed there;
    benchmark/dataset events are only ever emitted from BenchmarkRunner.run()
    directly through the real CallbackDispatcher.
    """

    def emit_combination_start(self, dataset_name: str, model_name: str, seed: int) -> None: ...

    def emit_combination_end(self, result: 'CombinationResult') -> None: ...


class BenchmarkCallback:
    """Base class for benchmark lifecycle observers. Override only what you need."""

    def on_benchmark_start(self, config: 'BenchmarkConfig') -> None:
        pass

    def on_benchmark_end(self, result: 'BenchmarkResult') -> None:
        pass

    def on_dataset_start(self, dataset_name: str) -> None:
        pass

    def on_dataset_end(self, dataset_name: str) -> None:
        pass

    def on_combination_start(self, dataset_name: str, model_name: str, seed: int) -> None:
        pass

    def on_combination_end(self, result: 'CombinationResult') -> None:
        pass


class CallbackDispatcher:
    """
    Fans a benchmark lifecycle event out to every registered callback.

    Always runs in the main process. A callback that raises is warned about
    and skipped — one broken observer must not abort a multi-hour run.
    """

    def __init__(self, callbacks: List[BenchmarkCallback]) -> None:
        self._callbacks = callbacks

    def _emit(self, method_name: str, *args) -> None:
        for cb in self._callbacks:
            try:
                getattr(cb, method_name)(*args)
            except Exception as e:
                warnings.warn(
                    f'BenchmarkCallback {cb.__class__.__name__}.{method_name}() raised: {e}'
                )

    def emit_benchmark_start(self, config: 'BenchmarkConfig') -> None:
        self._emit('on_benchmark_start', config)

    def emit_benchmark_end(self, result: 'BenchmarkResult') -> None:
        self._emit('on_benchmark_end', result)

    def emit_dataset_start(self, dataset_name: str) -> None:
        self._emit('on_dataset_start', dataset_name)

    def emit_dataset_end(self, dataset_name: str) -> None:
        self._emit('on_dataset_end', dataset_name)

    def emit_combination_start(self, dataset_name: str, model_name: str, seed: int) -> None:
        self._emit('on_combination_start', dataset_name, model_name, seed)

    def emit_combination_end(self, result: 'CombinationResult') -> None:
        self._emit('on_combination_end', result)


class QueueEventEmitter:
    """
    Combination-event emitter used inside a joblib worker process.

    Same emit_combination_* interface as CallbackDispatcher, but instead of
    invoking callbacks it puts the event on a multiprocessing Manager Queue
    for QueueListener to replay through the real CallbackDispatcher in the
    main process.
    """

    def __init__(self, event_queue: EventQueue) -> None:
        self._queue = event_queue

    def emit_combination_start(self, dataset_name: str, model_name: str, seed: int) -> None:
        self._queue.put(('combination_start', (dataset_name, model_name, seed)))

    def emit_combination_end(self, result: 'CombinationResult') -> None:
        self._queue.put(('combination_end', (result,)))


class QueueListener:
    """
    Background thread that drains a multiprocessing Manager Queue of
    combination events emitted by joblib worker processes (via
    QueueEventEmitter) and replays each one through a CallbackDispatcher in
    the main process, in arrival order.
    """

    _SENTINEL = None

    def __init__(self, event_queue: EventQueue, dispatcher: CallbackDispatcher) -> None:
        self._queue      = event_queue
        self._dispatcher = dispatcher
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._queue.put(self._SENTINEL)
        self._thread.join()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._SENTINEL:
                return
            event_name, args = item
            getattr(self._dispatcher, f'emit_{event_name}')(*args)
