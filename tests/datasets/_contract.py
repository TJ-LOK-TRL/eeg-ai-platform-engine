# tests/datasets/_contract.py
"""Shared contract assertion for all BaseDataset subclasses."""

from __future__ import annotations

import numpy as np

from src.datasets.core.base_dataset import BaseDataset


def assert_dataset_contract(dataset: BaseDataset, n_subjects_expected: int = None) -> None:
    """
    Assert that a dataset satisfies the BaseDataset contract.
    Must be called after dataset.get_data() has been invoked.
    """
    X, y = dataset.get_data()
    n_trials, n_channels, n_times = X.shape

    # ── basic shapes ──────────────────────────────────────────────────────────
    assert X.ndim == 3,    f'X must be 3D, got {X.ndim}D'
    assert X.dtype == np.float32, f'X must be float32, got {X.dtype}'
    assert y.ndim == 1,    f'y must be 1D, got {y.ndim}D'
    assert len(y) == n_trials

    # ── subjects_per_trial ────────────────────────────────────────────────────
    per_trial = dataset.subjects_per_trial
    assert per_trial.ndim == 1
    assert len(per_trial) == n_trials

    # ── lengths all equal ─────────────────────────────────────────────────────
    assert len(X) == len(y) == len(per_trial)

    # ── properties ───────────────────────────────────────────────────────────
    assert dataset.sfreq > 0
    assert dataset.n_channels > 0
    assert dataset.n_classes > 0
    assert len(dataset.class_names) == dataset.n_classes
    assert n_channels == dataset.n_channels
    assert n_times > 0

    # ── specs ─────────────────────────────────────────────────────────────────
    specs = dataset.specs
    assert specs.n_channels == dataset.n_channels
    assert specs.n_classes  == dataset.n_classes
    assert specs.n_times    == n_times
    assert specs.sfreq      == dataset.sfreq

    # ── subject ids consistency ───────────────────────────────────────────────
    unique_subjects = set(per_trial.tolist())
    declared = set(dataset.subjects)
    assert unique_subjects.issubset(declared), (
        f'subjects_per_trial contains undeclared subjects: {unique_subjects - declared}'
    )

    if n_subjects_expected is not None:
        assert len(unique_subjects) == n_subjects_expected

    # ── tmin < tmax ───────────────────────────────────────────────────────────
    assert dataset.tmin < dataset.tmax
