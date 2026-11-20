# tests/evaluation/test_execution.py
"""
Focused unit tests for src.evaluation.evaluators.execution's checkpoint
run_id logic, isolated from the full BenchmarkRunner pipeline.

Covers the three things that were broken:
  1. isinstance(model, NNWrapper) never matched a LazyModel-wrapped
     NNWrapper, so _configure_checkpointing was a silent no-op for every
     benchmark-configured NN model.
  2. run_id was f'run_{id(model)}', a Python object address. Two distinct,
     simultaneously-alive objects always have different id() in CPython
     (no reuse possible while both are referenced), so an id()-based
     scheme can never agree across the "killed" and "resumed" model
     instances even when they represent the exact same piece of work -
     unlike a fingerprint+data+seed based digest.
  3. Found via an actual smoke test run (not by inspection): the fix for
     (2) initially only hashed in the evaluator's split random_state, which
     stays constant across a benchmark's outer `seeds:` loop by design. So
     every seed repeat of the same (dataset, model, subject) collided on
     one run_id, and every repeat after the first silently "resumed" into
     the first repeat's already-trained weights instead of training its
     own - corrupting the seed-variance measurement multi-seed benchmarks
     exist to produce. Fixed by also hashing in torch.initial_seed(),
     which reflects the outer loop seed via set_global_seed().
"""

from __future__ import annotations

import numpy as np
import torch

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators.execution import _configure_checkpointing, _make_checkpoint_run_id
from src.models.cnn1d_model import CNN1DHParams, CNN1DModel
from src.models.wrappers.lazy_model import LazyModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.callbacks import CheckpointCallback
from src.training.trainer_config import TrainerConfig
from src.utils.setup_seed import set_global_seed

_SPECS = DataSpecs(n_channels=4, n_classes=2, n_times=32, sfreq=64.0)
_rng   = np.random.default_rng(0)
_X     = _rng.standard_normal((8, 4, 32)).astype(np.float32)


def _make_nn_wrapper(checkpoint_dir) -> NNWrapper:
    cfg = TrainerConfig(
        n_epochs=1,
        callbacks=[CheckpointCallback(checkpoint_dir=str(checkpoint_dir), every_n_epochs=1)],
    )
    return NNWrapper(
        nn_model=CNN1DModel(_SPECS, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1)),
        training=SingleRun(cfg),
        device='cpu',
    )


class TestConfigureCheckpointingUnwrapsLazyModel:
    def test_direct_nn_wrapper_gets_run_id_set(self, tmp_path):
        model = _make_nn_wrapper(tmp_path)
        assert model.uses_checkpoints
        _configure_checkpointing(model, _X, random_state=42)
        assert model._run_id is not None

    def test_lazy_model_wrapped_nn_wrapper_also_gets_run_id_set(self, tmp_path):
        """This is the actual shape every benchmark-configured NN model has
        (LazyModel(factory=lambda specs: NNWrapper(...))). Before the fix,
        this silently did nothing."""
        lazy = LazyModel('CNN1D', factory=lambda specs: _make_nn_wrapper(tmp_path))
        lazy.instantiate(_SPECS)
        assert lazy.inner.uses_checkpoints

        _configure_checkpointing(lazy, _X, random_state=42)

        assert lazy.inner._run_id is not None

    def test_model_without_checkpoint_dir_is_untouched(self, tmp_path):
        cfg = TrainerConfig(n_epochs=1, callbacks=[])
        model = NNWrapper(
            nn_model=CNN1DModel(_SPECS, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1)),
            training=SingleRun(cfg),
            device='cpu',
        )
        assert not model.uses_checkpoints
        _configure_checkpointing(model, _X, random_state=42)
        assert model._run_id is None


class TestMakeCheckpointRunIdDeterminism:
    def test_same_config_data_seed_gives_same_id_across_distinct_objects(self, tmp_path):
        """Two separate, simultaneously-alive NNWrapper instances built from
        identical config always have different id() in CPython - an
        id()-based run_id could never agree here. The fingerprint-based
        scheme must."""
        model_a = _make_nn_wrapper(tmp_path)
        model_b = _make_nn_wrapper(tmp_path)
        assert id(model_a) != id(model_b)

        run_id_a = _make_checkpoint_run_id(model_a, _X, random_state=42)
        run_id_b = _make_checkpoint_run_id(model_b, _X, random_state=42)
        assert run_id_a == run_id_b

    def test_different_training_data_gives_different_id(self, tmp_path):
        model = _make_nn_wrapper(tmp_path)
        X_other = _rng.standard_normal(_X.shape).astype(np.float32)

        run_id_1 = _make_checkpoint_run_id(model, _X, random_state=42)
        run_id_2 = _make_checkpoint_run_id(model, X_other, random_state=42)
        assert run_id_1 != run_id_2

    def test_different_split_random_state_gives_different_id(self, tmp_path):
        model = _make_nn_wrapper(tmp_path)

        run_id_1 = _make_checkpoint_run_id(model, _X, random_state=42)
        run_id_2 = _make_checkpoint_run_id(model, _X, random_state=43)
        assert run_id_1 != run_id_2

    def test_different_global_seed_gives_different_id(self, tmp_path):
        """The actual bug, caught by an end-to-end smoke test run: a
        benchmark's outer `seeds:` loop keeps the split random_state
        constant on purpose (see module docstring) and instead varies
        weight init via set_global_seed(). Two calls with the same
        random_state but a different global seed (as two repeats of the
        same combination would see) must produce different run_ids -
        otherwise repeat #2 silently resumes into repeat #1's weights."""
        model = _make_nn_wrapper(tmp_path)
        try:
            set_global_seed(42)
            run_id_42 = _make_checkpoint_run_id(model, _X, random_state=42)

            set_global_seed(43)
            run_id_43 = _make_checkpoint_run_id(model, _X, random_state=42)

            assert run_id_42 != run_id_43
        finally:
            set_global_seed(42)

    def test_run_id_reflects_torch_initial_seed(self, tmp_path):
        """Direct check that the global seed component is really
        torch.initial_seed() and not, say, accidentally always 0."""
        model = _make_nn_wrapper(tmp_path)
        try:
            torch.manual_seed(123)
            run_id_a = _make_checkpoint_run_id(model, _X, random_state=42)
            assert torch.initial_seed() == 123

            torch.manual_seed(456)
            run_id_b = _make_checkpoint_run_id(model, _X, random_state=42)
            assert torch.initial_seed() == 456

            assert run_id_a != run_id_b
        finally:
            set_global_seed(42)

    def test_different_hyperparams_gives_different_id(self, tmp_path):
        cfg = TrainerConfig(
            n_epochs=1,
            callbacks=[CheckpointCallback(checkpoint_dir=str(tmp_path), every_n_epochs=1)],
        )
        model_a = NNWrapper(
            nn_model=CNN1DModel(_SPECS, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1)),
            training=SingleRun(cfg),
            device='cpu',
        )
        model_b = NNWrapper(
            nn_model=CNN1DModel(_SPECS, CNN1DHParams(n_filters=16, kernel_size=3, n_layers=1)),
            training=SingleRun(cfg),
            device='cpu',
        )
        run_id_a = _make_checkpoint_run_id(model_a, _X, random_state=42)
        run_id_b = _make_checkpoint_run_id(model_b, _X, random_state=42)
        assert run_id_a != run_id_b
