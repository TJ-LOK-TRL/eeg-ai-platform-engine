# src/training/procedures.py
"""
Training procedures: how a network is trained on the data its fit receives, as one or more
Trainer runs. A procedure holds the TrainerConfig of each run; a Trainer always does one run.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, Type

import os

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from src.models.core.base_nn import BaseNN
from src.training.callbacks import Callback, CheckpointCallback, ModelSelectionCallback
from src.training.trainer import Trainer
from src.training.trainer_config import PARAM_GROUP_SELECTORS, TrainerConfig

_PROCEDURES: Dict[str, Type['BaseTrainingProcedure']] = {}


class BaseTrainingProcedure(ABC):
    """
    Trains a model in place on (X, y), with (X_val, y_val) when given; labels arrive encoded.
    run_id names the checkpoint files of the runs, when their configs save checkpoints.

    The validation trials arrive as the training trials do (e.g. whole, for a random crop of
    the training batches) and are evaluated through the run's eval_view (that crop's fixed
    window), so a procedure may also train on them. The trained network is evaluated on other
    trials through the same view (test_view).
    """

    # the fields that hold a TrainerConfig, rebuilt from their dict by from_dict
    CONFIG_FIELDS: ClassVar[Tuple[str, ...]] = ()
    # whether fit needs (X_val, y_val)
    NEEDS_VALIDATION: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _PROCEDURES[cls.__name__] = cls

    @abstractmethod
    def fit(
        self,
        model:         BaseNN,
        device:        torch.device,
        X:             np.ndarray,
        y:             np.ndarray,
        X_val:         Optional[np.ndarray],
        y_val:         Optional[np.ndarray],
        label_encoder: LabelEncoder,
        run_id:        Optional[str] = None,
    ) -> Dict[str, Any]:
        """Trains the model; returns what the training did (the model's fit_info)."""

    @staticmethod
    def eval_view(config: TrainerConfig, X: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """X as a run under config evaluates it: each callback's eval_view in turn; unchanged without such callbacks."""
        if X is None:
            return None
        for cb in config.callbacks:
            X = cb.eval_view(X)
        return X

    def test_view(self, X: np.ndarray) -> np.ndarray:
        """X as the trained network is evaluated on it: the eval_view of the last run, the one its validation went through."""
        return self.eval_view(self.configs()[-1], X)

    def configs(self) -> List[TrainerConfig]:
        return [c for c in (getattr(self, name) for name in self.CONFIG_FIELDS) if c is not None]

    @property
    def uses_checkpoints(self) -> bool:
        return any(isinstance(cb, CheckpointCallback) for c in self.configs() for cb in c.callbacks)

    def to_dict(self) -> Dict[str, Any]:
        params = {f.name: getattr(self, f.name) for f in fields(self)}
        return {'procedure': type(self).__name__,
                **{k: v.to_dict() if isinstance(v, TrainerConfig) else v for k, v in params.items()}}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> 'BaseTrainingProcedure':
        d = dict(d)
        cls = _PROCEDURES[d.pop('procedure')]
        return cls(**{k: TrainerConfig.from_dict(v) if k in cls.CONFIG_FIELDS and v is not None else v
                      for k, v in d.items()})


def training_procedures() -> Dict[str, Type[BaseTrainingProcedure]]:
    """Every training procedure class, by name."""
    return dict(_PROCEDURES)


@dataclass
class SingleRun(BaseTrainingProcedure):
    """One run under config: trains on (X, y) and validates on (X_val, y_val) when given."""
    CONFIG_FIELDS: ClassVar[Tuple[str, ...]] = ('config',)

    config: TrainerConfig = field(default_factory=TrainerConfig)

    def fit(self, model, device, X, y, X_val, y_val, label_encoder, run_id=None):
        trainer = Trainer(model, device, self.config)
        if run_id is not None:
            trainer.set_run_id(run_id)
        outcome = trainer.fit(X, y, label_encoder, self.eval_view(self.config, X_val), y_val)
        return {'epochs': outcome.epochs_run, 'best_epoch': outcome.best_epoch, 'stopped_by': outcome.stopped_by}


@dataclass
class _StopAtTarget(Callback):
    """Stops the run once the validation loss is below the target (or at it, when inclusive)."""
    name: ClassVar[str] = 'stop_at_target'

    target:    float
    inclusive: bool = False

    def reached(self, loss: float) -> bool:
        return loss <= self.target if self.inclusive else loss < self.target

    def on_epoch_end(self, epoch, logs) -> bool:
        return self.reached(logs['val_loss'])

    def clone(self) -> '_StopAtTarget':
        return _StopAtTarget(self.target, self.inclusive)

    def to_dict(self) -> dict:
        return {'target': self.target, 'inclusive': self.inclusive}


@dataclass
class RetrainOnValidation(BaseTrainingProcedure):
    """
    Two runs: the validation trials first choose the model, then join the training trials.

    Phase 1 trains on (X, y) under `config`, whose model-selecting callback picks the best epoch;
    its weights and its optimizer state are restored. The target is phase 1's training loss at
    that epoch (Goodfellow et al., 2016, algorithm 7.3): the loss of the restored model on (X, y)
    in eval mode, through the eval_view, computed after the run like the validation loss.

    Phase 2 trains on X + X_val, from that optimizer state, under `retrain_config` (default:
    `config`) without its model-selecting callback, so it ends with its last epoch. It stops once
    the validation loss on `monitor_on` (the validation trials, or training + validation) is below
    the target (at or below it with target_inclusive), or after max_epochs (default: phase 1's
    best epoch). With check_before_training the restored model is evaluated first, and phase 2
    may train no epoch; that check counts as one of max_epochs, as in braindecode. The lr, weight
    decay and scheduler of phase 2 are its config's; only the optimizer's per-parameter state
    (e.g. Adam's moments) comes from phase 1. Phase 2's n_epochs is its cap, so retrain_config's
    n_epochs is not used, and a scheduler of phase 2 spans the cap.

    Every evaluation (validation, target, monitoring) goes through the configs' eval_view, so
    phase 2 joins the trials as they arrive (e.g. whole, cropped like the training trials) and
    the two phases must evaluate them the same way.

    braindecode (Schirrmeister et al., 2017): monitor_on='validation', max_epochs=None,
    check_before_training=True, target_inclusive=False; phase 1 picks the latest epoch of best
    validation accuracy. IFNet (Wang et al., 2023): monitor_on='train_and_validation',
    max_epochs=500, check_before_training=False, target_inclusive=True; phase 1 picks the epoch
    whose validation loss is at least 1% below the previous best.
    """
    CONFIG_FIELDS: ClassVar[Tuple[str, ...]] = ('config', 'retrain_config')
    NEEDS_VALIDATION: ClassVar[bool] = True

    config:                TrainerConfig = field(default_factory=TrainerConfig)
    retrain_config:        Optional[TrainerConfig] = None
    monitor_on:            Literal['validation', 'train_and_validation'] = 'validation'
    max_epochs:            Optional[int] = None
    check_before_training: bool = False
    target_inclusive:      bool = False

    def __post_init__(self):
        if not any(isinstance(cb, ModelSelectionCallback) for cb in self.config.callbacks):
            raise ValueError('RetrainOnValidation: the phase 1 config needs a callback that selects the model '
                             '(early stopping or best model).')
        if self.monitor_on not in ('validation', 'train_and_validation'):
            raise ValueError(f"monitor_on must be 'validation' or 'train_and_validation', got {self.monitor_on!r}.")
        if self.max_epochs is not None and self.max_epochs < 1:
            raise ValueError(f'max_epochs must be >= 1 (or None for phase 1\'s best epoch), got {self.max_epochs}.')
        optimizers = [c.optimizer for c in self.configs()]
        groups = [[{k: g[k] for k in PARAM_GROUP_SELECTORS if k in g} for g in c.param_group_overrides or []]
                  for c in self.configs()]
        if any(o != optimizers[0] for o in optimizers) or any(g != groups[0] for g in groups):
            raise ValueError('The two phases continue one optimizer, so they need the same optimizer and '
                             f'param_group_overrides selecting the same parameters, got {optimizers} and {groups}.')

    def fit(self, model, device, X, y, X_val, y_val, label_encoder, run_id=None):
        if X_val is None or y_val is None:
            raise ValueError('RetrainOnValidation needs validation trials: give the evaluation a validation split.')
        if X.shape[1:] != X_val.shape[1:]:
            raise ValueError(f'Phase 2 joins the training and validation trials, but they have shapes {X.shape[1:]} and '
                             f'{X_val.shape[1:]}; the validation trials must arrive as the training trials do.')
        base = self.retrain_config or self.config
        positions = np.arange(np.prod(X.shape[1:]), dtype=np.float64).reshape((1,) + X.shape[1:])
        if base is not self.config and not np.array_equal(self.eval_view(self.config, positions),
                                                          self.eval_view(base, positions)):
            raise ValueError('The two phases evaluate the trials differently (their callbacks\' eval_view), so phase 2 '
                             'could not be compared with the target of phase 1.')
        phase1 = Trainer(model, device, self.config)
        record = self._phase1_record(phase1, run_id)
        if record is not None and record.exists():
            done = torch.load(record, map_location=device, weights_only=False)
            model.load_state_dict(done['model_state'])
            print(f'  Phase 1 already done, from {record}')
        else:
            if run_id is not None:
                phase1.set_run_id(f'{run_id}_phase1')
            outcome = phase1.fit(X, y, label_encoder, self.eval_view(self.config, X_val), y_val,
                                 keep_best_optimizer_state=True)
            if outcome.best_epoch is None:
                raise RuntimeError('Phase 1 selected no epoch (e.g. its monitored value was always NaN): '
                                   'there is no model to continue from.')
            done = {'epochs': outcome.epochs_run, 'best_epoch': outcome.best_epoch,
                    'optimizer_state': outcome.best_optimizer_state,
                    'target': phase1.eval_loss(self.eval_view(self.config, X), y)}
            if record is not None:
                partial = record.with_name(record.name + '.partial')
                torch.save({**done, 'model_state': model.state_dict()}, partial)
                os.replace(partial, record)

        X_all, y_all = np.concatenate([X, X_val]), np.concatenate([y, y_val])
        X_mon, y_mon = (X_val, y_val) if self.monitor_on == 'validation' else (X_all, y_all)
        X_mon = self.eval_view(base, X_mon)
        stop = _StopAtTarget(done['target'], self.target_inclusive)
        max_epochs = self.max_epochs or done['best_epoch']
        info = {'phase1_epochs': done['epochs'], 'best_epoch': done['best_epoch'], 'target': done['target'],
                'phase2_max_epochs': max_epochs, 'phase2_epochs': 0, 'reached_target': False}
        if self.check_before_training:
            max_epochs -= 1
            if stop.reached(phase1.eval_loss(X_mon, y_mon)):
                return {**info, 'reached_target': True}
        if max_epochs < 1:
            return info

        callbacks = [cb for cb in base.callbacks if not isinstance(cb, ModelSelectionCallback)] + [stop]
        phase2 = Trainer(model, device, replace(base, n_epochs=max_epochs, callbacks=callbacks))
        if run_id is not None:
            phase2.set_run_id(f'{run_id}_phase2')
        outcome = phase2.fit(X_all, y_all, label_encoder, X_mon, y_mon, optimizer_state=done['optimizer_state'])
        return {**info, 'phase2_epochs': outcome.epochs_run, 'reached_target': outcome.stopped_by == stop.name}

    @staticmethod
    def _phase1_record(phase1: Trainer, run_id: Optional[str]) -> Optional[Path]:
        """Where phase 1's result is kept, so a resumed fit goes straight to phase 2; None without checkpoints or run id."""
        if phase1.checkpoint_dir is None or run_id is None:
            return None
        phase1.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return phase1.checkpoint_dir / f'checkpoint_{run_id}_phase1_done.pt'
