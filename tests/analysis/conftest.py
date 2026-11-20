# tests/analysis/conftest.py
import numpy as np
import pytest


@pytest.fixture
def eeg():
    """Small synthetic EEG: 20 trials, 8 channels, 256 samples at 256 Hz."""
    rng         = np.random.default_rng(0)
    X           = rng.standard_normal((20, 8, 256)).astype(np.float32)
    y           = np.array(['A'] * 10 + ['B'] * 10)
    sfreq       = 256.0
    subject_ids = np.array([1] * 10 + [2] * 10)
    return X, y, sfreq, subject_ids
