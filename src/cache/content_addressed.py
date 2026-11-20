# src/cache/content_addressed.py
"""
ContentAddressedCache — generic SHA-256 content-addressed cache.

Keyed by a deterministic hash over all inputs that affect the result:
  - evaluator.fingerprint() — includes model identity, data fingerprint,
    and all evaluation protocol parameters
  - dataset display name
  - global seed (torch/numpy seed — affects NN weight initialisation)

Two runs produce the same key if and only if every input is identical.
The model_name is NOT part of the digest (already inside fingerprint),
but is passed separately for human-readable filenames and the index.

Usage:
    cache = ContentAddressedCache[MyResult](
        cache_dir=Path('results/.cache'),
        from_dict=MyResult.from_dict,
    )
    key    = cache.make_key(evaluator=ev, dataset_name='BCICompIV2a', global_seed=42)
    result = cache.load(key, model_name=model.name)
    if result is None:
        result = run_evaluation(...)
        cache.save(key, result, model_name=model.name)
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

from src.cache.base import Cacheable
from src.evaluation.evaluators.base import BaseEvaluator
from src.utils.io import atomic_write_json

T = TypeVar('T', bound=Cacheable)


# ─── cache key ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ContentCacheKey:
    """
    Immutable key that uniquely identifies an evaluation result.

    Fields
    ------
    dataset_name : str
        Name of the dataset in the benchmark (DatasetEntry.name).
    eval_params : str
        evaluator.fingerprint() — includes model identity, data fingerprint,
        split params, and all protocol parameters.
    global_seed : int
        set_global_seed() value — affects NN weight initialisation.
        Pass 0 for sklearn models where global seed has no effect.
    """

    dataset_name: str
    eval_params:  str
    global_seed:  int

    @property
    def digest(self) -> str:
        """Full SHA-256 hex digest over all key fields."""
        payload = json.dumps({
            'dataset_name': self.dataset_name,
            'eval_params':  self.eval_params,
            'global_seed':  self.global_seed,
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def short(self) -> str:
        """First 32 characters of the digest — used in filenames and the index."""
        return self.digest[:32]

    def filename(self, model_name: str) -> str:
        """Human-readable filename. model_name is display-only, not part of digest."""
        ds  = self.dataset_name.lower()[:20].replace(' ', '_')
        mdl = model_name.lower()[:24].replace(' ', '_').replace('+', '_')
        return f'{self.short}__{ds}__{mdl}.json'


# ─── cache ────────────────────────────────────────────────────────────────────

class ContentAddressedCache(Generic[T]):
    """
    Generic content-addressed cache keyed by SHA-256.

    Parameters
    ----------
    cache_dir : Path
        Directory where cache files are stored. Created on first use.
    from_dict : callable
        Deserialisation function for the result type T.
    enabled : bool
        When False all operations are no-ops.
    write_index : bool
        When False, save() skips index.json entirely. Use this when several
        processes write into the same cache_dir concurrently (e.g. one
        BenchmarkRunner per SLURM node sharing a filesystem) - index.json is
        purely a human-readable summary, never consulted by load(), and its
        read-modify-write update is not safe under concurrent writers (see
        _update_index). The individual result files remain fully correct and
        collision-free either way, since each is named after its own content
        digest. Call rebuild_index() once, from a single process, after all
        writers are done, to regenerate index.json from the result files.
    """

    INDEX_FILE: str = 'index.json'

    def __init__(
        self,
        cache_dir: Path,
        from_dict: Callable[[Dict[str, Any]], T],
        enabled:     bool = True,
        write_index: bool = True,
    ) -> None:
        self.cache_dir:   Path                           = Path(cache_dir)
        self._from_dict:  Callable[[Dict[str, Any]], T]  = from_dict
        self.enabled:     bool                           = enabled
        self.write_index: bool                           = write_index
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── key construction ──────────────────────────────────────────────────────

    def make_key(
        self,
        evaluator:    BaseEvaluator,
        dataset_name: str,
        global_seed:  int = 0,
    ) -> ContentCacheKey:
        """
        Build a ContentCacheKey from a BaseEvaluator and the dataset's name.

        The evaluator is the single source of truth — its fingerprint()
        includes model identity, data fingerprint, and all protocol params.
        global_seed is passed separately because it is set outside the
        evaluator (via set_global_seed()) and affects NN results.

        Parameters
        ----------
        evaluator    : any BaseEvaluator subclass instance
        dataset_name : the dataset's name in the benchmark
        global_seed  : set_global_seed() value; 0 for sklearn models
        """
        return ContentCacheKey(
            dataset_name= dataset_name,
            eval_params=  evaluator.fingerprint(),
            global_seed=  global_seed,
        )

    # ── load / save ───────────────────────────────────────────────────────────

    def load(self, key: ContentCacheKey, model_name: str = '') -> Optional[T]:
        """
        Return the cached result if it exists and the digest matches, else None.

        Parameters
        ----------
        key        : ContentCacheKey
        model_name : str — used only to derive the filename; not part of digest
        """
        if not self.enabled:
            return None

        path = self.cache_dir / key.filename(model_name)
        if not path.exists():
            return None

        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('digest') != key.digest:
                return None
            return self._from_dict(payload['result'])
        except Exception:
            return None

    def save(self, key: ContentCacheKey, result: T, model_name: str = '') -> None:
        """
        Atomically persist a result.

        Parameters
        ----------
        key        : ContentCacheKey
        result     : T — must implement Cacheable (to_dict)
        model_name : str — used only for filename and index; not part of digest
        """
        if not self.enabled:
            return

        path = self.cache_dir / key.filename(model_name)
        atomic_write_json(path, {
            'digest':      key.digest,
            'short':       key.short,
            'model_name':  model_name,
            'dataset':     key.dataset_name,
            'eval_params': key.eval_params,
            'global_seed': key.global_seed,
            'saved_at':    time.strftime('%Y-%m-%dT%H:%M:%S'),
            'result':      result.to_dict(),
        })
        if self.write_index:
            self._update_index(key, result, model_name)

    # ── index ─────────────────────────────────────────────────────────────────

    def _update_index(self, key: ContentCacheKey, result: T, model_name: str) -> None:
        """Maintain a flat index.json for human inspection."""
        index_path = self.cache_dir / self.INDEX_FILE
        index: Dict[str, Any] = {}

        if index_path.exists():
            try:
                index = json.loads(index_path.read_text(encoding='utf-8'))
            except Exception:
                index = {}

        accuracy = getattr(result, 'accuracy_mean', None)

        index[key.short] = {
            'digest':      key.digest,
            'dataset':     key.dataset_name,
            'model':       model_name,
            'global_seed': key.global_seed,
            'accuracy':    round(float(accuracy), 4) if accuracy is not None else None,
            'saved_at':    time.strftime('%Y-%m-%dT%H:%M:%S'),
            'file':        key.filename(model_name),
        }

        atomic_write_json(index_path, index)

    # ── utilities ─────────────────────────────────────────────────────────────

    def list_entries(self) -> Dict[str, Dict[str, Any]]:
        """Return the full index as a dict."""
        index_path = self.cache_dir / self.INDEX_FILE
        if not index_path.exists():
            return {}
        return json.loads(index_path.read_text(encoding='utf-8'))

    def stats(self) -> Dict[str, int]:
        cache_files = [p for p in self.cache_dir.glob('*.json') if p.name != self.INDEX_FILE]
        return {
            'total_entries': len(cache_files),
            'cache_files':   len(cache_files),
        }

    def load_all(self) -> List[T]:
        """
        Deserialise every result file in cache_dir, ignoring index.json.
        The source of truth for reconstructing an aggregate result set
        (e.g. a BenchmarkResult) from a cache_dir shared by several
        concurrent writers - does not depend on index.json at all.
        """
        results: List[T] = []
        if not self.enabled:
            return results
        for path in self.cache_dir.glob('*.json'):
            if path.name == self.INDEX_FILE:
                continue
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
                results.append(self._from_dict(payload['result']))
            except Exception:
                continue
        return results

    def rebuild_index(self) -> None:
        """
        Regenerate index.json from scratch by scanning every result file in
        cache_dir. Safe to call from a single process after all concurrent
        writers (e.g. one per SLURM node, with write_index=False) are done -
        the result files are the source of truth, index.json is derived.
        """
        if not self.enabled:
            return

        index: Dict[str, Any] = {}
        for path in self.cache_dir.glob('*.json'):
            if path.name == self.INDEX_FILE:
                continue
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
            except Exception:
                continue
            short = payload.get('short', path.stem)
            index[short] = {
                'digest':      payload.get('digest'),
                'dataset':     payload.get('dataset'),
                'model':       payload.get('model_name'),
                'global_seed': payload.get('global_seed'),
                'accuracy':    payload.get('result', {}).get('accuracy_mean'),
                'saved_at':    payload.get('saved_at'),
                'file':        path.name,
            }

        atomic_write_json(self.cache_dir / self.INDEX_FILE, index)

    def clear(self) -> None:
        """Delete all cache files (not the directory itself)."""
        for p in self.cache_dir.glob('*.json'):
            p.unlink()
        print(f'[ContentAddressedCache] Cleared: {self.cache_dir}')

    def print_index(self) -> None:
        entries = self.list_entries()
        if not entries:
            print('Cache is empty.')
            return
        print(f'Cache: {self.cache_dir}  ({len(entries)} entries)')
        print(f'  {"Hash":<34} {"Dataset":<22} {"Model":<28} {"Acc":>6}  Saved at')
        print(f'  {"-"*34} {"-"*22} {"-"*28} {"-"*6}  {"-"*16}')
        for short, m in sorted(entries.items(), key=lambda x: x[1].get('saved_at', '')):
            acc = f'{m["accuracy"]:.3f}' if m.get('accuracy') is not None else '  n/a'
            print(
                f'  {short:<34} {m["dataset"]:<22} {m["model"]:<28}'
                f' {acc:>6}  {m.get("saved_at", "?")}'
            )