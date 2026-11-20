import copy
import math
import os
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, TypedDict, Union
import numpy as np
import torch

from src.training.callbacks.registry import register_callback


class TrainingLogs(TypedDict):
    train_loss:      Optional[float]
    train_acc:       Optional[float]
    val_loss:        Optional[float]
    val_acc:         Optional[float]
    model_state:     Dict[str, torch.Tensor]
    optimizer_state: Dict[str, object]
    scaler_state:    Dict[str, object]
    scheduler_state: Optional[Dict[str, object]]
    label_encoder:   object
    callbacks:       List['Callback']


class TrainContext(TypedDict):
    model:     torch.nn.Module
    X_train:   torch.Tensor              # the run's training trials on the device, as trials (before the input adapter and any batch callback)
    X_val:     Optional[torch.Tensor]    # its validation trials on the device as the network's input, None without validation
    callbacks: List['Callback']


class Callback(ABC):
    """Base class for all training callbacks."""

    name: ClassVar[str]

    def on_epoch_end(self, epoch: int, logs: TrainingLogs) -> bool:
        return False

    def on_batch_start(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """A training batch before the model sees it; returns the batch to train on (default: unchanged)."""
        return X, y

    def on_train_epoch_end(self, epoch: int, context: TrainContext) -> None:
        """After the epoch's training batches, before its validation: may adjust the model (default: nothing)."""

    def on_step_end(self, model: torch.nn.Module) -> None:
        """After each optimizer step: may adjust the model's weights, in place (default: nothing)."""

    def eval_view(self, X: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """
        Training trials as the evaluation sees them: what of this callback's batch transformation
        also applies to validation and test trials (e.g. a random crop's fixed window; nothing
        of a mixing). Numpy arrays or torch tensors, returned as the same type. Default: unchanged.
        """
        return X

    def reset(self) -> None:
        pass

    def state_dict(self) -> Dict[str, Any]:
        """What the callback accumulated during the run (its dataclass fields marked 'state'), for checkpoints."""
        if not is_dataclass(self):
            return {}
        return {f.name: getattr(self, f.name) for f in fields(self) if f.metadata.get('state')}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for name, value in state.items():
            setattr(self, name, value)

    @abstractmethod
    def clone(self) -> 'Callback':
        pass

    @abstractmethod
    def to_dict(self) -> dict:
        pass


class ModelSelectionCallback(Callback):
    """
    A callback that picks the epoch whose weights the run ends with (best_state, best_epoch, both
    reset to None and -1 by reset()); a run has at most one. With keep_optimizer_state set, it also
    keeps the optimizer state of that epoch (best_optimizer_state), for a run that another one
    continues.

    ties='last' also picks an epoch whose value equals the best so far, so the latest of equal
    epochs wins; with 'first' only an improvement does.
    """

    keep_optimizer_state: bool = False

    def _select(self, epoch: int, logs: TrainingLogs) -> None:
        self.best_epoch = epoch + 1
        self.best_state = {k: v.cpu().clone() for k, v in logs['model_state'].items()}
        if self.keep_optimizer_state:
            self.best_optimizer_state = copy.deepcopy(logs['optimizer_state'])


@register_callback
@dataclass
class LoggerCallback(Callback):
    name: ClassVar[str] = 'logger'

    every_n_epochs: int = 10
    metrics: List[str] = field(
        default_factory=lambda: ['train_loss', 'val_loss', 'train_acc', 'val_acc']
    )

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def on_epoch_end(self, epoch: int, logs: TrainingLogs) -> bool:
        if (epoch + 1) % self.every_n_epochs == 0:
            available = {k: v for k, v in logs.items() if k in self.metrics and v is not None}
            metrics_str = '  '.join(f'{k}: {v:.4f}' for k, v in available.items())
            print(f'  Epoch [{epoch + 1}] {metrics_str}')
        return False

    def clone(self) -> 'LoggerCallback':
        return LoggerCallback(every_n_epochs=self.every_n_epochs, metrics=self.metrics.copy())


@register_callback
@dataclass
class EarlyStoppingCallback(ModelSelectionCallback):
    """Stops after `patience` epochs without an improvement of more than min_delta, and selects the best epoch."""
    name: ClassVar[str] = 'early_stopping'

    patience: int = 50
    min_delta: float = 1e-4
    monitor: str = 'val_loss'
    mode: Literal['min', 'max'] = 'min'
    ties: Literal['first', 'last'] = 'first'

    _best_value: float = field(init=False, repr=False, default=0.0, metadata={'state': True})
    _patience_counter: int = field(init=False, repr=False, default=0, metadata={'state': True})
    best_state: Optional[Dict] = field(init=False, repr=False, default=None, metadata={'state': True})
    best_epoch: int = field(init=False, repr=False, default=-1, metadata={'state': True})
    best_optimizer_state: Optional[Dict] = field(init=False, repr=False, default=None, metadata={'state': True})
    best_val_loss: float = field(init=False, repr=False, default=float('inf'), metadata={'state': True})

    def __post_init__(self):
        self._best_value = float('inf') if self.mode == 'min' else float('-inf')

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if not f.metadata.get('state')}

    def _is_improvement(self, current: float) -> bool:
        if self.mode == 'min':
            return current < self._best_value - self.min_delta
        return current > self._best_value + self.min_delta

    def on_epoch_end(self, epoch: int, logs: TrainingLogs) -> bool:
        value = logs.get(self.monitor)
        if value is None:
            raise ValueError(
                f"EarlyStoppingCallback: '{self.monitor}' not found in logs. "
                f"Available: {list(logs.keys())}"
            )

        val_loss = logs.get('val_loss')
        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss

        if self._is_improvement(value):
            self._best_value = value
            self._patience_counter = 0
            self._select(epoch, logs)
        else:
            self._patience_counter += 1
            if self.ties == 'last' and value == self._best_value:
                self._select(epoch, logs)

        if self._patience_counter >= self.patience:
            print(
                f'  Early stopping at epoch {epoch + 1},'
                f' best {self.monitor}: {self._best_value:.4f}'
            )
            return True
        return False

    def reset(self) -> None:
        self._best_value = float('inf') if self.mode == 'min' else float('-inf')
        self._patience_counter = 0
        self.best_state = None
        self.best_epoch = -1
        self.best_optimizer_state = None
        self.best_val_loss = float('inf')

    def clone(self) -> 'EarlyStoppingCallback':
        return EarlyStoppingCallback(**self.to_dict())


@register_callback
@dataclass
class BestModelCallback(ModelSelectionCallback):
    """
    Selects the best epoch without stopping the run. An improvement must beat the best value by
    more than the fraction min_rel_delta of its magnitude, e.g. 0.01 for a loss at least 1% lower.
    """
    name: ClassVar[str] = 'best_model'

    monitor: str = 'val_acc'
    mode: Literal['min', 'max'] = 'max'
    ties: Literal['first', 'last'] = 'first'
    min_rel_delta: float = 0.0

    _best_value: float = field(init=False, repr=False, default=0.0, metadata={'state': True})
    best_state: Optional[Dict] = field(init=False, repr=False, default=None, metadata={'state': True})
    best_epoch: int = field(init=False, repr=False, default=-1, metadata={'state': True})
    best_optimizer_state: Optional[Dict] = field(init=False, repr=False, default=None, metadata={'state': True})
    best_val_loss: float = field(init=False, repr=False, default=float('inf'), metadata={'state': True})

    def __post_init__(self):
        self._best_value = float('-inf') if self.mode == 'max' else float('inf')

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if not f.metadata.get('state')}

    def _is_improvement(self, current: float) -> bool:
        best = self._best_value
        margin = self.min_rel_delta * abs(best) if self.min_rel_delta and math.isfinite(best) else 0.0
        return current > best + margin if self.mode == 'max' else current < best - margin

    def on_epoch_end(self, epoch: int, logs: TrainingLogs) -> bool:
        value = logs.get(self.monitor)
        if value is None:
            raise ValueError(
                f"BestModelCallback: '{self.monitor}' not found in logs. "
                f"Available: {list(logs.keys())}"
            )

        val_loss = logs.get('val_loss')
        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss

        if self._is_improvement(value):
            self._best_value = value
            self._select(epoch, logs)
        elif self.ties == 'last' and value == self._best_value:
            self._select(epoch, logs)
        return False

    def reset(self) -> None:
        self._best_value = float('-inf') if self.mode == 'max' else float('inf')
        self.best_state = None
        self.best_epoch = -1
        self.best_optimizer_state = None
        self.best_val_loss = float('inf')

    def clone(self) -> 'BestModelCallback':
        return BestModelCallback(**self.to_dict())


@register_callback
@dataclass
class CheckpointCallback(Callback):
    """
    Every every_n_epochs, saves what a killed run needs to resume: the weights, the optimizer,
    scaler and scheduler states, the state of the other callbacks and the random generators
    (torch, CUDA, numpy, python), so the resumed run draws what the uninterrupted one would have.
    Meant to run after the other callbacks of an epoch, so the saved states all belong to that
    epoch and the generators are those the next epoch starts from.
    """
    name: ClassVar[str] = 'checkpoint'

    checkpoint_dir: str = 'checkpoints'
    every_n_epochs: int = 50

    current_id: str = field(init=False, repr=False, default='default', metadata={'state': True})

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if not f.metadata.get('state')}

    def set_run_id(self, run_id: str) -> None:
        self.current_id = run_id

    def on_epoch_end(self, epoch: int, logs: TrainingLogs) -> bool:
        if (epoch + 1) % self.every_n_epochs == 0:
            self.save(epoch, logs)
        return False

    def save(self, epoch: int, logs: TrainingLogs, stopped_by: Optional[str] = None) -> None:
        """
        Writes the checkpoint of this epoch. stopped_by names the callback that ended the run at
        this epoch, so a resumed run does not train past it. Written to a temporary file first,
        so a kill during the write leaves the previous checkpoint whole.
        """
        path = Path(self.checkpoint_dir)
        path.mkdir(parents=True, exist_ok=True)
        file_path = path / f'checkpoint_{self.current_id}.pt'
        partial = file_path.with_name(file_path.name + '.partial')
        torch.save({
            'epoch': epoch,
            'run_id': self.current_id,
            'stopped_by': stopped_by,
            'model_state': logs['model_state'],
            'optimizer_state': logs['optimizer_state'],
            'scaler_state': logs['scaler_state'],
            'scheduler_state': logs['scheduler_state'],
            'callbacks_state': {cb.name: cb.state_dict() for cb in logs['callbacks'] if cb is not self},
            'rng_state': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate(),
                          'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
            'label_encoder': logs['label_encoder'],
        }, partial)
        os.replace(partial, file_path)
        print(f'  Checkpoint saved: {file_path}')

    def clone(self) -> 'CheckpointCallback':
        return CheckpointCallback(**self.to_dict())
