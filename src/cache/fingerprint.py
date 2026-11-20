# src/cache/fingerprint.py
"""
Deterministic fingerprinting functions for cache key construction.

Used by ContentAddressedCache.make_key to derive a stable, unique identity
from each input that could affect an evaluation result.

Each function is intentionally narrow — it only extracts what is needed to
distinguish two runs, not a full serialisation of the object.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import numpy as np

from src.datasets.core.base_dataset import BaseDataset
from src.models.core.i_model import IModel

def data_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    """
    SHA-256 fingerprint of raw array bytes.

    Detects any change in data values, shape, or dtype introduced by
    different datasets or preprocessing pipelines.
    """
    # same digest as sha256(X.tobytes() + y.tobytes()), without copying the arrays
    digest = hashlib.sha256(np.ascontiguousarray(X).data)
    digest.update(np.ascontiguousarray(y).data)
    return digest.hexdigest()