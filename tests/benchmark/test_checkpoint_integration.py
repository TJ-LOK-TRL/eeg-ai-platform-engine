# tests/benchmark/test_checkpoint_integration.py
"""
End-to-end check: does configuring a CheckpointCallback on a benchmark model
actually produce resumable checkpoints when driven through BenchmarkRunner,
the same way a real YAML-configured NN model does (LazyModel wrapping
NNWrapper)?

Uses an in-memory synthetic dataset (no disk I/O, no MNE download) so this
stays fast regardless of what real EEG datasets are available locally.

This exercises src.evaluation.evaluators.execution._configure_checkpointing,
which used to be a silent no-op for every benchmark-configured NN model
(the isinstance check never matched LazyModel) and, even when it did match
NNWrapper directly, used a run_id based on id(model) that could never be
reproduced by a later process. Both are fixed; this test would fail against
the old implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from src.benchmark.config import BenchmarkConfig, ModelEntry
from src.benchmark.runner import BenchmarkRunner
from src.models.cnn1d_model import CNN1DHParams, CNN1DModel
from src.models.wrappers.nn_wrapper import NNWrapper
from src.training.procedures import SingleRun
from src.training.callbacks import CheckpointCallback
from src.training.callbacks.callbacks import Callback, TrainingLogs
from src.training.trainer_config import TrainerConfig

from ._helpers import dummy_entry, fixed_split


# ── test-only callback: simulates a SLURM time-limit kill ────────────────────

class _KillSwitch(Callback):
    """
    Aborts training at the first batch after a given epoch, to simulate a job
    being killed mid-training. to_dict() always returns {} so its presence does
    not perturb the model fingerprint (and therefore the checkpoint run_id)
    between the "killed" run and the "resumed" run - only CheckpointCallback
    and the real hyperparameters should affect that identity.
    """
    name: ClassVar[str] = 'kill_switch'

    def __init__(self, kill_after_epoch: int) -> None:
        self.kill_after_epoch = kill_after_epoch
        self._epochs_done = 0

    def reset(self) -> None:
        self._epochs_done = 0

    def on_epoch_end(self, epoch: int, logs: TrainingLogs) -> bool:
        self._epochs_done = epoch + 1
        return False

    def on_batch_start(self, X, y):
        if self._epochs_done > self.kill_after_epoch:
            raise RuntimeError('Simulated SLURM time-limit kill')
        return X, y

    def clone(self) -> '_KillSwitch':
        return _KillSwitch(self.kill_after_epoch)

    def to_dict(self) -> dict:
        return {}


# ── config builders ───────────────────────────────────────────────────────────

def _make_config(tmp_path: Path, checkpoint_dir: Path, n_epochs: int, kill_after_epoch: int) -> BenchmarkConfig:
    def factory(specs):
        cfg = TrainerConfig(
            n_epochs=n_epochs,
            batch_size=4,
            callbacks=[
                CheckpointCallback(checkpoint_dir=str(checkpoint_dir), every_n_epochs=1),
                _KillSwitch(kill_after_epoch=kill_after_epoch),
            ],
        )
        return NNWrapper(
            nn_model=CNN1DModel(specs, CNN1DHParams(n_filters=8, kernel_size=3, n_layers=1)),
            training=SingleRun(cfg),
            device='cpu',
        )

    return BenchmarkConfig(
        name='checkpoint_integration',
        datasets=[dummy_entry(subjects=[1])],
        models=[ModelEntry('CNN1D', factory)],
        evaluation=fixed_split(test_ratio=0.3, validation_ratio=0.0),
        output_dir=str(tmp_path / 'bench_out'),
        seeds=[42],
        skip_errors=True,
        verbose=0,
    )


# ── tests ──────────────────────────────────────────────────────────────────────

class TestBenchmarkCheckpointIntegration:
    def test_checkpoint_activates_through_lazy_model(self, tmp_path):
        """A CheckpointCallback configured on a LazyModel-wrapped NNWrapper
        must actually produce a checkpoint file, named with a run_id
        derived from the model/data/seed identity, when run through
        BenchmarkRunner.

        Before the fix, _configure_checkpointing's isinstance(model, NNWrapper)
        check never matched LazyModel, so set_run_id() was never called and
        CheckpointCallback silently kept writing to its dataclass default
        filename, checkpoint_default.pt, regardless of which model/subject/
        seed was training - a collision hazard whenever more than one
        combination shares a checkpoint_dir. Asserting the filename is NOT
        that default is what actually distinguishes the fix from the bug;
        the file itself gets created either way since CheckpointCallback
        does not gate on run_id being set.
        """
        checkpoint_dir = tmp_path / 'checkpoints'
        config = _make_config(tmp_path, checkpoint_dir, n_epochs=2, kill_after_epoch=2)

        result = BenchmarkRunner(config).run()

        assert len(result.combinations) == 1
        assert not result.combinations[0].failed, result.combinations[0].error
        ckpt_files = list(checkpoint_dir.glob('checkpoint_*.pt'))
        assert len(ckpt_files) == 1
        assert ckpt_files[0].name != 'checkpoint_default.pt'

    def test_resume_after_simulated_kill(self, tmp_path, capsys):
        """Run 1 is killed (via exception) right after epoch 0. Run 2 uses
        a fresh set of model/trainer instances (as a new process would,
        after a SLURM requeue) with the same target n_epochs, and must pick
        up from the checkpoint instead of restarting from epoch 0."""
        checkpoint_dir = tmp_path / 'checkpoints'

        # Run 1: killed after epoch 0.
        config1 = _make_config(tmp_path, checkpoint_dir, n_epochs=3, kill_after_epoch=0)
        result1 = BenchmarkRunner(config1).run()

        assert len(result1.combinations) == 1
        combo1 = result1.combinations[0]
        assert combo1.failed
        assert 'Simulated SLURM time-limit kill' in combo1.error

        ckpt_files = list(checkpoint_dir.glob('checkpoint_*.pt'))
        assert len(ckpt_files) == 1
        assert ckpt_files[0].name != 'checkpoint_default.pt'
        import torch
        ckpt = torch.load(ckpt_files[0], map_location='cpu')
        assert ckpt['epoch'] == 0

        # Run 2: same target n_epochs, kill switch set to never trigger,
        # fresh BenchmarkRunner/config/model instances -> simulates a new
        # process picking the job back up.
        config2 = _make_config(tmp_path, checkpoint_dir, n_epochs=3, kill_after_epoch=3)
        capsys.readouterr()
        result2 = BenchmarkRunner(config2).run()
        out = capsys.readouterr().out

        assert 'Resuming from checkpoint' in out
        assert 'Resumed from epoch 1' in out

        assert len(result2.combinations) == 1
        combo2 = result2.combinations[0]
        assert not combo2.failed, combo2.error

        ckpt = torch.load(ckpt_files[0], map_location='cpu')
        assert ckpt['epoch'] == 2
