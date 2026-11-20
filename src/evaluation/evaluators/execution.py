# src/evaluation/evaluators/execution.py
"""
Low-level execution engine shared by all evaluators.

Responsibilities:
  - Clone the model before fitting (preserves the original for reuse)
  - Optionally split a validation set from training data
  - Fit, predict, compute accuracy
  - Handle NNWrapper-specific checkpointing

What this module does NOT do:
  - Caching (handled externally by LabeledCache / ContentAddressedCache)
  - Model persistence (removed — unused and duplicated by the cache layer)
  - Score-based early stopping across folds (removed with save_model)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from src.models.core.i_model import IModel


def execute_run(
    model:        IModel,
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    X_test:       np.ndarray,
    y_test:       np.ndarray,
    X_val:        Optional[np.ndarray] = None,
    y_val:        Optional[np.ndarray] = None,
    random_state: int                  = 42,
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Fit a cloned model on training data and evaluate on test data.

    The model is cloned before fitting so the original instance is never
    mutated - safe to reuse across folds and seeds.

    Parameters
    ----------
    model : IModel
        Model to fit. Cloned internally.
    X_train, y_train : arrays
        Training data.
    X_test, y_test : arrays
        Test data.
    X_val, y_val : arrays, optional
        Validation data, already carved out of the raw training trials by
        the caller's BaseEvaluator._preprocess_split (before any
        split_preprocessor ran) — passed to model.fit(X_val=..., y_val=...)
        for early stopping when not None.
    random_state : int
        Seed folded into the NN checkpoint run_id (see _configure_checkpointing).

    Returns
    -------
    score : float
        Accuracy on X_test.
    y_pred : np.ndarray
        Predicted labels.
    y_test : np.ndarray
        Ground-truth labels (returned for convenience).
    fit_info : dict
        The fitted model's fit_info(): what its fit chose ({} for most models).
    """
    cloned = model.clone()
    _configure_checkpointing(cloned, X_train, random_state)

    if X_val is not None:
        cloned.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    else:
        cloned.fit(X_train, y_train)

    y_pred = cloned.predict(X_test)
    score  = float(np.mean(y_pred == y_test))

    return score, y_pred, y_test, cloned.fit_info()

def _configure_checkpointing(model: IModel, X_train: np.ndarray, random_state: int) -> None:
    """
    No-op for most models. For NNWrapper (including one wrapped inside a
    LazyModel, which is how every benchmark-configured NN model actually
    arrives here), ensures the trainer has a stable, deterministic run_id
    so per-run checkpoints do not overwrite each other AND can be found
    again by a later process (e.g. after a job is killed and requeued).

    The run_id is derived from the model's fingerprint (architecture +
    hyperparameters + trainer config), the training data actually used
    for this fold/subject, the split's random_state, and the current
    global RNG seed (see _make_checkpoint_run_id). Two calls that represent
    "the same piece of work" always produce the same run_id, even across
    separate Python processes, unlike the previous id(model)-based scheme,
    which changed on every process restart and silently broke resume.

    Only relevant when the model's training procedure saves checkpoints.
    """
    from src.models.wrappers.lazy_model import LazyModel
    from src.models.wrappers.nn_wrapper import NNWrapper
    target = model.inner if isinstance(model, LazyModel) else model
    if isinstance(target, NNWrapper) and target.uses_checkpoints:
        target.set_run_id(_make_checkpoint_run_id(target, X_train, random_state))


def _make_checkpoint_run_id(model: IModel, X_train: np.ndarray, random_state: int) -> str:
    """
    Deterministic id for (model config, training data, split seed, global
    seed).

    random_state here is the evaluator's split seed (its random_state field),
    which stays constant across a benchmark's outer `seeds:` loop by design -
    every seed repeat must train/evaluate on the exact same train/test split
    so the only thing that varies between repeats is the model's own
    stochasticity. That outer loop seed instead varies weight initialisation
    via set_global_seed(), called in BenchmarkRunner._run_combination()
    immediately before the model is instantiated and this function runs, so
    torch.initial_seed() reflects it at this point.

    Without folding in the global seed, every seed repeat of the same
    (dataset, model, subject) combination would collide on one run_id, and
    each repeat after the first would silently "resume" straight into the
    first repeat's already-trained weights instead of training its own,
    corrupting exactly the seed-variance measurement multi-seed benchmarks
    exist to produce. Caught via a real end-to-end smoke test run, not by
    inspection.

    TODO: reading torch.initial_seed() here works because
    set_global_seed() always runs immediately before this in the current
    call chain, but that is an implicit coupling to global mutable state,
    not a guarantee - a future refactor could thread the global seed
    explicitly through BaseEvaluator/execute_run instead (BenchmarkRunner
    already has it as `seed` in _run_combination) so this function does not
    have to infer it from torch's RNG state.
    """
    # hash the buffer in place: tobytes() would copy X_train first (22 GB for DeepConvNet's
    # sliding windows on Schirrmeister2017)
    data_digest = hashlib.sha256(np.ascontiguousarray(X_train).data).hexdigest()
    global_seed = torch.initial_seed()
    payload     = f'{model.fingerprint()}|{data_digest}|{random_state}|{global_seed}'
    return hashlib.sha256(payload.encode()).hexdigest()[:16]