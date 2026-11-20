# src/cache/labeled.py
"""
LabeledCache — generic human-readable label+seed keyed cache.

Stores any Cacheable result type under a deterministic, human-readable key
derived from a caller-supplied label and an integer seed:

    {safe_label}__seed{seed:03d}.json

Writes are atomic via .tmp + rename (see src/utils/io.atomic_write_json).
On construction, leftover .tmp files from previous crashes are removed.

Designed for studies where the caller controls and names the configurations
explicitly, as opposed to ContentAddressedCache which derives the key from
the content of the inputs via SHA-256.

Usage:
    cache = LabeledCache[RunRecord](
        cache_dir=Path('results/seeded/my_study/cache'),
        from_dict=RunRecord.from_dict,
    )
    if not cache.is_done('V2_J6_Q2_k55', seed=42):
        result = run(...)
        cache.save('V2_J6_Q2_k55', seed=42, item=result)
    items = cache.load_all()
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, Generic, List, Optional, TypeVar

from src.cache.base import Cacheable
from src.utils.io import atomic_write_json

T = TypeVar('T', bound=Cacheable)


class LabeledCache(Generic[T]):
    """
    Crash-safe cache keyed by a human-readable (label, seed) pair.

    Parameters
    ----------
    cache_dir : Path
        Directory where cache files are stored. Created if it does not exist.
    from_dict : callable
        Deserialisation function for the result type T.
        Typically MyResult.from_dict.
    """

    def __init__(
        self,
        cache_dir: Path,
        from_dict: Callable[[Dict], T],
    ) -> None:
        self.cache_dir: Path                  = Path(cache_dir)
        self._from_dict: Callable[[Dict], T]  = from_dict
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_tmp()

    # startup

    def _cleanup_tmp(self) -> None:
        """Remove leftover .tmp files from previous crashes."""
        stale: List[Path] = list(self.cache_dir.glob('*.tmp'))
        for f in stale:
            f.unlink()
        if stale:
            print(f'[LabeledCache] Removed {len(stale)} stale .tmp file(s).', flush=True)

    # key

    @staticmethod
    def _key(label: str, seed: int) -> str:
        """Deterministic, filesystem-safe key for a (label, seed) pair."""
        safe = label.replace('/', '_').replace(' ', '_')
        return f'{safe}__seed{seed:03d}'

    def _path(self, label: str, seed: int) -> Path:
        return self.cache_dir / f'{self._key(label, seed)}.json'

    # queries

    def is_done(self, label: str, seed: int) -> bool:
        """Return True if this (label, seed) pair has a completed cache entry."""
        return self._path(label, seed).exists()

    def load(self, label: str, seed: int) -> Optional[T]:
        """Load a single entry by label and seed. Returns None if not cached."""
        path = self._path(label, seed)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            return self._from_dict(payload['item'])
        except Exception as exc:
            print(f'[LabeledCache] Warning: could not load {path.name}: {exc}', flush=True)
            return None

    def load_all(self) -> List[T]:
        """
        Load all completed entries from disk.
        Called once at startup to restore prior state into memory.
        Unreadable files are skipped with a warning.
        """
        items: List[T] = []
        for path in sorted(self.cache_dir.glob('*.json')):
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
                items.append(self._from_dict(payload['item']))
            except Exception as exc:
                print(f'[LabeledCache] Warning: could not load {path.name}: {exc}', flush=True)
        return items

    # persistence

    def save(self, label: str, seed: int, item: T) -> None:
        """
        Atomically persist an item to disk.
        The .json file appears only after a successful rename — no partial writes.
        """
        atomic_write_json(self._path(label, seed), {
            'saved_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'label':    label,
            'seed':     seed,
            'item':     item.to_dict(),
        })

    # utilities

    def clear(self) -> None:
        """Delete all cache files (not the directory itself)."""
        for p in self.cache_dir.glob('*.json'):
            p.unlink()
        print(f'[LabeledCache] Cleared: {self.cache_dir}')

    def list_keys(self) -> List[str]:
        """Return all cached filenames (without extension) for inspection."""
        return [p.stem for p in sorted(self.cache_dir.glob('*.json'))]