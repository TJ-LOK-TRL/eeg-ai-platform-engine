# tests/test_data_digests.py
"""
The evaluator fingerprint (cache key), the checkpoint run_id and data_fingerprint hash array
buffers in place instead of through tobytes(). The digests must stay exactly the old ones, or
existing cache entries and checkpoints would no longer be found.
"""

import hashlib

import numpy as np
import pytest
import torch

from src.cache.fingerprint import data_fingerprint
from src.evaluation.evaluators import execution
from src.evaluation.evaluators.base import _fingerprint_value

_ARRAYS = [
    np.random.default_rng(0).standard_normal((4, 3, 50)).astype(np.float32),
    np.random.default_rng(1).standard_normal((4, 3, 50))[:, :, 5:30],      # non-contiguous view
    np.random.default_rng(2).standard_normal((6, 5)).T,                    # Fortran order
    np.arange(12, dtype=np.int64),
    np.array(3.5),
    np.empty((0, 3), dtype=np.float32),
]


@pytest.mark.parametrize('array', _ARRAYS)
def test_fingerprint_value_digest_unchanged(array):
    assert _fingerprint_value(array) == hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@pytest.mark.parametrize('array', _ARRAYS)
def test_data_fingerprint_digest_unchanged(array):
    y = np.arange(5)
    assert data_fingerprint(array, y) == hashlib.sha256(array.tobytes() + y.tobytes()).hexdigest()


class _Model:
    def fingerprint(self):
        return 'model'


@pytest.mark.parametrize('array', _ARRAYS)
def test_checkpoint_run_id_unchanged(array):
    torch.manual_seed(7)
    data_digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
    expected = hashlib.sha256(f'model|{data_digest}|42|7'.encode()).hexdigest()[:16]
    assert execution._make_checkpoint_run_id(_Model(), array, 42) == expected
