# src/models/wrappers/cached_trial_features.py
"""
CachedTrialFeatures: a per-trial cache for the split-independent part of any
encoder (trial_features()), reusable across different train/test splits of
the same data.

Each trial is cached on its own, keyed by its raw content (+ the encoder's
class and hyperparameters), so a trial computed once is reused no matter
which other trials share its batch or which split or fold it lands in - see
papers/mypapers/benchmark/analysis/HANDOFF_feature_cache.md.

Two stores, either or both:
  - cache_dir: one .npy file per trial on disk, kept across runs;
  - memory_gb: RAM shared by every instance in the process (an encoder is
    cloned for every fold, and the clones find the same trials), at most
    memory_gb GiB, the least recently used trials dropped first. In front of
    the disk when both are on.

fit_from_trial_features()/transform_from_trial_features() are deliberately
never cached here - they're the split-dependent part and are supposed to be
cheap; caching them would either be wrong (their output legitimately
differs per split) or pointless.

Usage:
    CachedTrialFeatures(FBCSPEncoder(specs, hparams), cache_dir='.cache/fbcsp_trials')
    CachedTrialFeatures(ITCEncoder(specs, hparams), cache_dir=None, memory_gb=16)
"""

import hashlib
import os
from collections import OrderedDict
from typing import List, Optional, Tuple

import numpy as np

from src.models.core.i_encoder import IEncoder
from src.models.core.base_encoder_wrapper import BaseEncoderWrapper


class _MemoryStore:
    """Trial features kept in RAM, keyed by (config, trial); the least recently used leave first."""

    def __init__(self):
        self.items: 'OrderedDict[Tuple[str, str], np.ndarray]' = OrderedDict()
        self.nbytes = 0

    def get(self, key: Tuple[str, str]) -> Optional[np.ndarray]:
        value = self.items.get(key)
        if value is not None:
            self.items.move_to_end(key)
        return value

    def put(self, key: Tuple[str, str], value: np.ndarray, max_bytes: int) -> None:
        """Keeps value (not a copy: the caller gives one it no longer changes), then drops the least
        recently used until at most max_bytes are kept; a value larger than max_bytes is not kept."""
        if key in self.items:
            self.items.move_to_end(key)
            return
        if value.nbytes > max_bytes:
            return
        self.items[key] = value
        self.nbytes += value.nbytes
        while self.nbytes > max_bytes:
            _, dropped = self.items.popitem(last=False)
            self.nbytes -= dropped.nbytes

    def clear(self) -> None:
        self.items.clear()
        self.nbytes = 0


# one store per process, shared by every CachedTrialFeatures
_MEMORY = _MemoryStore()


class CachedTrialFeatures(BaseEncoderWrapper):
    def __init__(
        self,
        encoder:   IEncoder,
        cache_dir: Optional[str] = '.cache/trial_features',
        memory_gb: float         = 0.0,
    ):
        super().__init__(encoder=encoder)
        if isinstance(memory_gb, bool) or not isinstance(memory_gb, (int, float)) or memory_gb < 0:
            raise ValueError(f'memory_gb must be a number >= 0, got {memory_gb!r}.')
        if cache_dir is None and memory_gb == 0:
            raise ValueError('CachedTrialFeatures needs a cache_dir, a memory_gb > 0, or both.')
        self.cache_dir  = cache_dir
        self.memory_gb  = memory_gb
        self._max_bytes = int(memory_gb * 2 ** 30)
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
        # ties cache entries to this encoder's class + hyperparams, so two
        # different configs sharing a store never collide.
        config_str        = self.encoder.__class__.__name__ + str(sorted(self.encoder.get_hyperparams().items()))
        self._config_hash = hashlib.md5(config_str.encode()).hexdigest()[:12]

    def _path(self, row_hash: str) -> str:
        return os.path.join(self.cache_dir, f'{self._config_hash}__{row_hash}.npy')

    def trial_features(self, X: np.ndarray) -> np.ndarray:
        row_hashes = [hashlib.md5(row.tobytes()).hexdigest() for row in X]
        rows: List[Optional[np.ndarray]] = [None] * len(X)
        in_memory = [False] * len(X)
        if self._max_bytes:
            for i, row_hash in enumerate(row_hashes):
                rows[i] = _MEMORY.get((self._config_hash, row_hash))
                in_memory[i] = rows[i] is not None
        if self.cache_dir is not None:
            for i, row_hash in enumerate(row_hashes):
                if rows[i] is None and os.path.exists(self._path(row_hash)):
                    rows[i] = np.load(self._path(row_hash))

        miss_idx = [i for i, row in enumerate(rows) if row is None]
        computed = None
        if miss_idx:
            # one batched call for every cache miss - preserves the
            # vectorization/setup-cost amortization most encoders rely on,
            # instead of computing trial_features() one row at a time.
            computed = self.encoder.trial_features(X[miss_idx])
            for local_i, global_i in enumerate(miss_idx):
                rows[global_i] = computed[local_i]
                if self.cache_dir is not None:
                    path = self._path(row_hashes[global_i])
                    tmp  = path + f'.tmp{os.getpid()}'
                    # write via an open file handle - np.save() silently appends
                    # '.npy' to a bare path string that doesn't already end in
                    # it, which would break the os.replace() below.
                    with open(tmp, 'wb') as f:
                        np.save(f, computed[local_i])
                    os.replace(tmp, path)

        if self._max_bytes:
            computed_here = set(miss_idx)
            for i, row_hash in enumerate(row_hashes):
                if not in_memory[i]:
                    # a computed row is part of the returned batch: the store keeps its own copy
                    row = rows[i].copy() if i in computed_here else rows[i]
                    _MEMORY.put((self._config_hash, row_hash), row, self._max_bytes)

        if computed is not None and len(miss_idx) == len(X):
            return computed       # every trial was just computed, in order: no second copy
        return np.stack(rows, axis=0)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        self.fit_from_trial_features(self.trial_features(X), y)

    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        return self.fit_transform_from_trial_features(self.trial_features(X), y)

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        return self.transform_from_trial_features(self.trial_features(X))

    def clone(self) -> 'CachedTrialFeatures':
        return CachedTrialFeatures(
            encoder=self.encoder.clone(),
            cache_dir=self.cache_dir,
            memory_gb=self.memory_gb,
        )

    @property
    def name(self) -> str:
        return f'CachedTrialFeatures({self.encoder.name})'
