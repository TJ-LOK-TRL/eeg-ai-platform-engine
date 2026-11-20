# src/benchmark/cache.py
"""
BenchmarkCache — ContentAddressedCache configured for CombinationResult objects.

A thin domain adapter: binds ContentAddressedCache[CombinationResult] so
benchmark code never needs to pass from_dict or deal with the generic directly.

The cache key is derived automatically from all inputs that affect the result:
  - model identity (name + hyperparameters)
  - dataset identity (name + SHA-256 fingerprint of X, y)
  - evaluation protocol (split type, ratios, sessions, etc.) and the split steps
  - random seed

Changing any of these inputs invalidates the entry automatically.

Usage:
    cache = BenchmarkCache(cache_dir=Path('reports/benchmark/.cache'))
    key   = cache.make_key(evaluator, dataset_name='BCICompIV2a', global_seed=42)
    result = cache.load(key)
    if result is None:
        result = run_evaluation(...)
        cache.save(key, result)
    cache.print_index()
"""

from __future__ import annotations

from pathlib import Path

from src.cache.content_addressed import ContentAddressedCache
from src.benchmark.results import CombinationResult


class BenchmarkCache(ContentAddressedCache[CombinationResult]):
    """
    Content-addressed cache for benchmark evaluation results.

    Parameters
    ----------
    cache_dir : Path | str
        Directory where cache files are stored. Created if it does not exist.
    enabled : bool
        When False all operations are no-ops (useful for debugging or dry runs).
    write_index : bool
        When False, skips index.json (see ContentAddressedCache). Set this
        False when multiple BenchmarkRunner processes share cache_dir, e.g.
        one per SLURM node - call BenchmarkCache.rebuild_index() once from a
        single process afterwards to regenerate it.
    """

    def __init__(
        self,
        cache_dir:   Path | str,
        enabled:     bool = True,
        write_index: bool = True,
    ) -> None:
        super().__init__(
            cache_dir=Path(cache_dir),
            from_dict=CombinationResult.from_dict,
            enabled=enabled,
            write_index=write_index,
        )