# src/training/trainer.py

import copy
import random
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple
from pathlib import Path
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.models.core.base_nn import BaseNN
from src.training.callbacks import Callback, CheckpointCallback, ModelSelectionCallback
from src.training.callbacks.callbacks import TrainingLogs
from src.training.schedulers import build_scheduler
from src.training.trainer_config import PARAM_GROUP_SELECTORS, ParamGroupOverride, TrainerConfig
from src.training.optimizers import build_optimizer
from src.training import cuda_graphs


def _selects(group: ParamGroupOverride, name: str, param: nn.Parameter, module: nn.Module) -> bool:
    """Whether a parameter, held by module under name, meets every selector of a parameter group."""
    if 'match' in group and re.search(group['match'], name) is None:
        return False
    ndim = group.get('ndim')
    if ndim is not None and param.dim() not in (ndim if isinstance(ndim, list) else [ndim]):
        return False
    classes = group.get('module')
    if classes is not None:
        held_by = {cls.__name__ for cls in type(module).__mro__}
        if held_by.isdisjoint(classes if isinstance(classes, list) else [classes]):
            return False
    return True


def _shuffled_batches(X: torch.Tensor, y: torch.Tensor, batch_size: int, drop_last: bool = False):
    """
    Yields the same batches, in the same order, with the same global RNG draws as
    `DataLoader(TensorDataset(X, y), batch_size, shuffle=True, drop_last=drop_last)` (torch 2.x): one draw for the
    iterator's base seed, one for the sampler's seed, then a randperm on a private generator.
    It gathers each batch with one indexing op instead of per-sample indexing plus collate
    (~0.7 ms per batch). Checked bit-for-bit against the DataLoader in tests/test_trainer_batches.py.
    """
    torch.empty((), dtype=torch.int64).random_()
    seed = int(torch.empty((), dtype=torch.int64).random_().item())
    generator = torch.Generator()
    generator.manual_seed(seed)
    perm = torch.randperm(len(X), generator=generator).to(X.device)
    stop = len(X) - len(X) % batch_size if drop_last else len(X)
    for start in range(0, stop, batch_size):
        idx = perm[start:start + batch_size]
        yield X[idx], y[idx]


# Trials per eval-mode forward (validation, eval_loss, predict), so memory does not grow with the
# set: a set up to this size is one forward, a larger one ceil(n / EVAL_BATCH_SIZE) near-equal parts.
EVAL_BATCH_SIZE = 256


def eval_logits(model: nn.Module, X: torch.Tensor, graphs: Optional[cuda_graphs.GraphedFit] = None) -> torch.Tensor:
    """
    Logits of X, forwarded part by part (see EVAL_BATCH_SIZE). The caller sets eval mode and no_grad.
    Each part of a split set is copied to its own memory first: a part is otherwise a view starting
    mid-set, and cuDNN picks its kernel by the input's address alignment, so the result would
    depend on where the part starts (and differ from a graph, which reads a buffer of its own).
    """
    n_parts = max(1, -(-len(X) // EVAL_BATCH_SIZE))
    logits = []
    for part in torch.tensor_split(X, n_parts):
        part = part.clone() if n_parts > 1 else part
        out = graphs.val_forward(part) if graphs is not None else None
        logits.append(out if out is not None else model(part))
    return logits[0] if n_parts == 1 else torch.cat(logits)


@dataclass
class FitOutcome:
    """What one Trainer.fit did."""
    epochs_run:           int                       # epochs trained, resumed ones included
    best_epoch:           Optional[int]             # the epoch whose weights were restored; None if none was
    best_optimizer_state: Optional[Dict[str, Any]]  # the optimizer state at best_epoch, when it was kept
    stopped_by:           Optional[str]             # the callback that ended the run; None if it ran n_epochs


class Trainer:
    """
    Centralized training loop for all PyTorch EEG models: one run of config.n_epochs at most.

    Labels: the training batch's y holds class indices, or class distributions (n, n_classes)
    after a callback that mixes labels (e.g. mixup); the training accuracy then counts the class
    of largest weight. Validation labels are always class indices.

    Loss:
        train_loss = loss_scale * CrossEntropy(label_smoothing) + l2_scale * manual_L2
                     + sum of aux_loss() of the modules that define it (e.g. DLSSNet's
                       reconstruction and orthonormality terms; none for most models)
        val_loss   = CrossEntropy(no smoothing, no L2)
    """

    def __init__(
        self,
        model_arch: BaseNN,
        device: torch.device,
        config: TrainerConfig,
    ):
        self.model_arch = model_arch
        self.device = device
        self.cfg = config
        self._aux_modules = [m for m in model_arch.modules() if hasattr(m, 'aux_loss')]
        # the checkpoint last, so it saves the other callbacks' states of the same epoch
        self.callbacks = sorted(config.build_callbacks(), key=lambda cb: isinstance(cb, CheckpointCallback))
        self._selector = next((cb for cb in self.callbacks if isinstance(cb, ModelSelectionCallback)), None)
        self._batch_callbacks = [cb for cb in self.callbacks if type(cb).on_batch_start is not Callback.on_batch_start]
        self._epoch_callbacks = [cb for cb in self.callbacks if type(cb).on_train_epoch_end is not Callback.on_train_epoch_end]
        self._step_callbacks = [cb for cb in self.callbacks if type(cb).on_step_end is not Callback.on_step_end]
        self._checkpoint = next((cb for cb in self.callbacks if isinstance(cb, CheckpointCallback)), None)
        self.checkpoint_dir = Path(self._checkpoint.checkpoint_dir) if self._checkpoint else None

    def _batch_start(self, X_batch: torch.Tensor, y_batch: torch.Tensor):
        """The training batch after every callback's on_batch_start (e.g. online augmentation)."""
        for cb in self._batch_callbacks:
            X_batch, y_batch = cb.on_batch_start(X_batch, y_batch)
        return X_batch, y_batch

    def _l2_loss(self) -> torch.Tensor:
        total = sum(
            m.l2_loss()
            for m in self.model_arch.modules()
            if hasattr(m, 'l2_loss')
        )
        # torch.zeros, not torch.tensor(0.0, device=...): same value, but the latter is a
        # host->device copy, which is not allowed inside a CUDA graph capture.
        return total if isinstance(total, torch.Tensor) else torch.zeros((), device=self.device)

    def _train_loss(self, X_batch: torch.Tensor, y_batch: torch.Tensor, criterion: nn.Module):
        """Training loss and logits of one batch - shared by the eager step and the captured graph."""
        logits = self.model_arch(X_batch)
        l2_loss = self.cfg.l2_scale * self._l2_loss()
        loss = self.cfg.loss_scale * criterion(logits, y_batch) + l2_loss
        for m in self._aux_modules:      # set by the forward pass above
            loss = loss + m.aux_loss()
        return loss, logits

    def _compute_accuracy(self, logits: torch.Tensor, y: torch.Tensor) -> float:
        return (torch.argmax(logits, dim=1) == y).float().mean().item()

    def _to_tensor(self, X: np.ndarray, y: Optional[np.ndarray] = None, adapt: bool = True):
        """X on the device as the network's input (through its input adapter), or as trials with adapt=False."""
        X_tensor = (self.model_arch.input_adapter.transform(X) if adapt else torch.as_tensor(X, dtype=torch.float32))
        X_tensor = X_tensor.to(self.device)
        if y is not None:
            return X_tensor, torch.LongTensor(y).to(self.device)
        return X_tensor, None

    def set_run_id(self, run_id: str) -> None:
        self.current_run_id = run_id
        for cb in self.callbacks:
            if isinstance(cb, CheckpointCallback):
                cb.set_run_id(run_id)

    def _resume_if_exists(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        scaler: torch.cuda.amp.GradScaler,
    ) -> Tuple[int, Optional[str]]:
        """
        (first epoch to train, the callback that had stopped the checkpoint's run or None). Only
        a run given a run id resumes: without one, its checkpoint file could be another fit's.
        """
        run_id = getattr(self, 'current_run_id', None)
        if self.checkpoint_dir is None or run_id is None:
            return 0, None
        path = self.checkpoint_dir / f'checkpoint_{run_id}.pt'
        if not path.exists():
            return 0, None
        print(f'  Resuming from checkpoint: {path}')
        # Training checkpoints are generated locally by this benchmark and
        # contain optimizer/scaler state plus a sklearn LabelEncoder.
        # PyTorch >= 2.6 defaults torch.load() to weights_only=True, which
        # cannot deserialize this complete checkpoint format.
        ckpt = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )
        self.model_arch.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scaler.load_state_dict(ckpt['scaler_state'])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt['scheduler_state'])
        for cb in self.callbacks:
            if cb.name in ckpt['callbacks_state']:
                cb.load_state_dict(ckpt['callbacks_state'][cb.name])
        self._restore_rng(ckpt['rng_state'])
        stopped_by = ckpt['stopped_by']
        print(f'  Resumed from epoch {ckpt["epoch"] + 1}' + (f' (stopped there by {stopped_by})' if stopped_by else ''))
        return ckpt['epoch'] + 1, stopped_by

    def _restore_rng(self, rng: Dict[str, Any]) -> None:
        """The random generators as the checkpoint saved them (moved back to the CPU: they are loaded onto the device)."""
        torch.set_rng_state(rng['torch'].cpu())
        np.random.set_state(rng['numpy'])
        random.setstate(rng['python'])
        if self.device.type == 'cuda' and rng['cuda'] is not None:
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.set_rng_state(rng['cuda'][index].cpu(), index)

    @staticmethod
    def _load_optimizer_state(optimizer: torch.optim.Optimizer, state: Dict[str, Any]) -> None:
        """
        The per-parameter state of another run (e.g. Adam's moments and step counts) under this
        run's own hyperparameters (lr, weight decay, ...): loading a state also loads the
        hyperparameters it was saved with, so they are put back. A copy is loaded, so the run
        leaves `state` untouched.
        """
        own = [{k: v for k, v in group.items() if k != 'params'} for group in optimizer.param_groups]
        optimizer.load_state_dict(copy.deepcopy(state))
        for group, hyperparams in zip(optimizer.param_groups, own):
            params = group['params']
            group.clear()
            group.update(hyperparams, params=params)

    def _restore_best_weights(self) -> Optional[int]:
        """Loads the selected epoch's weights; returns that epoch, None when no epoch was selected."""
        cb = self._selector
        if cb is None or cb.best_state is None:
            return None
        print(
            f'  Restoring best weights '
            f'(epoch {cb.best_epoch}, '
            f'{cb.monitor}: {cb._best_value:.4f})'
        )
        self.model_arch.load_state_dict(
            {k: v.to(self.device) for k, v in cb.best_state.items()}
        )
        return cb.best_epoch

    def _val_metrics(
        self,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        graphs: Optional[cuda_graphs.GraphedFit],
    ) -> Tuple[float, float]:
        """Loss (no label smoothing, no L2) and accuracy of the model in eval mode, the loss over all trials at once."""
        was_training = self.model_arch.training
        self.model_arch.eval()
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=False):
                val_logits = eval_logits(self.model_arch, X_val, graphs)
                val_loss = nn.CrossEntropyLoss()(val_logits, y_val).item()
                val_acc  = self._compute_accuracy(val_logits, y_val)
        self.model_arch.train(was_training)
        return val_loss, val_acc

    def eval_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """The validation loss of the current model on (X, y), y encoded: the same computation as each epoch's."""
        X_tensor, y_tensor = self._to_tensor(X, y)
        return self._val_metrics(X_tensor, y_tensor, None)[0]

    def _get_optimizer_params(self) -> list:
        overrides = self.cfg.param_group_overrides
        if not overrides:
            return list(self.model_arch.parameters())
        # each parameter goes to the first override whose selectors it meets, the rest to a last group;
        # parameters in the order of named_parameters()
        groups = [{**{k: v for k, v in o.items() if k not in PARAM_GROUP_SELECTORS}, 'params': []} for o in overrides]
        rest, seen = [], set()
        for module_name, module in self.model_arch.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                if id(param) in seen:
                    continue
                seen.add(id(param))
                name = f'{module_name}.{param_name}' if module_name else param_name
                group = next((g for o, g in zip(overrides, groups) if _selects(o, name, param, module)), None)
                (group['params'] if group is not None else rest).append(param)
        if rest:
            groups.append({'params': rest})
        return groups

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        label_encoder: LabelEncoder,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        optimizer_state: Optional[Dict[str, Any]] = None,
        keep_best_optimizer_state: bool = False,
    ) -> FitOutcome:
        """
        One run. optimizer_state starts the optimizer from another run's state (see
        _load_optimizer_state); keep_best_optimizer_state also returns the optimizer state of the
        selected epoch, for a run that continues this one.
        """
        self._check_shapes(X_train, X_val)
        # CUDA graph replay of the training step when this architecture is validated for it (see
        # src/training/cuda_graphs.py): bit-identical results, so it is an execution detail and not
        # part of TrainerConfig/the cache key. A replay that ever differs from eager raises
        # GraphMismatch on its first use (always during the first epoch, before any checkpoint), and
        # the fit is rerun in eager from the exact starting state.
        criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)
        graphs = cuda_graphs.GraphedFit.plan(
            self.model_arch, self.device, lambda x, y: self._train_loss(x, y, criterion),
        )
        start_from = (optimizer_state, keep_best_optimizer_state)
        if graphs is None:
            return self._fit(X_train, y_train, label_encoder, X_val, y_val, None, *start_from)
        start = cuda_graphs.FitSnapshot(self.model_arch)
        try:
            outcome = self._fit(X_train, y_train, label_encoder, X_val, y_val, graphs, *start_from)
            graphs.close(outcome='graphed_fits')
        except cuda_graphs.GraphMismatch as e:
            print(f'  CUDA graphs: replay differs from eager ({e}) - rerunning this fit in eager')
            graphs.close(outcome='mismatches')
            start.restore(self.model_arch)
            outcome = self._fit(X_train, y_train, label_encoder, X_val, y_val, None, *start_from)
        finally:
            graphs.close()
        return outcome

    def _check_shapes(self, X_train: np.ndarray, X_val: Optional[np.ndarray]) -> None:
        """
        The trials as this run evaluates them (each callback's eval_view of the training trials)
        must have the shape the network is built for, when they are (n_trials, n_channels, n_times)
        trials its specs describe (not e.g. images), and the validation trials that shape too.
        """
        seen = X_train[:1]
        for cb in self.callbacks:
            seen = cb.eval_view(seen)
        specs = self.model_arch.specs
        if seen.ndim == 3 and tuple(seen.shape[1:]) != (specs.n_channels, specs.n_times):
            raise ValueError(f'The network is built for trials of shape {(specs.n_channels, specs.n_times)}, but this run '
                             f'evaluates the training trials {tuple(X_train.shape[1:])} as {tuple(seen.shape[1:])} '
                             '(through the callbacks\' eval_view); build it for the trials as evaluated.')
        if X_val is not None and tuple(X_val.shape[1:]) != tuple(seen.shape[1:]):
            raise ValueError(f'The validation trials have shape {tuple(X_val.shape[1:])}, but this run evaluates trials of '
                             f'shape {tuple(seen.shape[1:])}; cut them through the callbacks\' eval_view.')

    def _fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        label_encoder: LabelEncoder,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
        graphs: Optional[cuda_graphs.GraphedFit],
        optimizer_state: Optional[Dict[str, Any]],
        keep_best_optimizer_state: bool,
    ) -> FitOutcome:
        for cb in self.callbacks:
            cb.reset()
        if self._selector is not None:
            self._selector.keep_optimizer_state = keep_best_optimizer_state

        # the training trials stay trials, so the batch callbacks see trials; each batch then goes
        # through the network's input adapter
        adapter = self.model_arch.input_adapter
        X_tensor, y_tensor = self._to_tensor(X_train, y_train, adapt=False)
        batch_size = self.cfg.batch_size
        n_batches = len(X_tensor) // batch_size if self.cfg.drop_last else -(-len(X_tensor) // batch_size)
        if self.cfg.drop_last and n_batches == 0:
            raise ValueError(f'drop_last with {len(X_tensor)} training trials and batch_size {batch_size}: '
                             'every batch would be dropped.')

        use_val = X_val is not None and y_val is not None
        if use_val:
            same = X_val is X_train and y_val is y_train      # validating on the training trials: one copy
            X_val_tensor, y_val_tensor = (adapter.transform(X_tensor), y_tensor) if same else self._to_tensor(X_val, y_val)


        optimizer = build_optimizer(
            self._get_optimizer_params(),
            name=self.cfg.optimizer,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            **self.cfg.optimizer_kwargs,
        )
        if optimizer_state is not None:
            self._load_optimizer_state(optimizer, optimizer_state)

        # build scheduler
        scheduler = build_scheduler(
            optimizer,
            self.cfg.scheduler,
            T_max=self.cfg.n_epochs,
            **self.cfg.scheduler_kwargs
        )

        train_criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)

        # Mixed precision (autocast/GradScaler) is intentionally kept disabled.
        # Measured across all 13 benchmark architectures at Schirrmeister2017
        # scale (128 channels, batch=64): only 5/13 speed up (up to 1.4x on
        # DeepConvNet/ShallowConvNet), the other 8 get slower (down to 0.6x on
        # GRU) - their per-step compute is too small for autocast's overhead
        # to pay off. Enabling it would also change training results
        # (not bit-identical), and doing so per-architecture would require a
        # new TrainerConfig field, which - since to_dict() auto-serializes
        # every dataclass field into the content-addressed cache key
        # (see NNWrapper.fingerprint(), execution.py's fingerprint hashing) -
        # would invalidate every already-cached NN benchmark result the
        # moment the field exists, regardless of its value. Not worth either
        # tradeoff for a result this mixed - see git history for the
        # measurement.
        is_cuda = False
        scaler = torch.cuda.amp.GradScaler('cuda', enabled=is_cuda)

        start_epoch, stopped_by = self._resume_if_exists(optimizer, scheduler, scaler)
        epochs_run = start_epoch

        # a run a callback had stopped is not trained past its stop
        for epoch in range(start_epoch, start_epoch if stopped_by else self.cfg.n_epochs):
            epochs_run = epoch + 1
            self.model_arch.train()
            # Accumulated on-device and only pulled to Python (.item()) once
            # per epoch below, instead of once per batch - a per-batch
            # .item() forces a GPU-CPU sync that blocks the Python loop from
            # queuing ahead of the GPU. Measured (interleaved, same process,
            # to rule out cross-run GPU-clock/contention noise) a modest and
            # architecture-dependent gain at Schirrmeister2017 scale (128
            # channels, batch=64): ~1.13x on CNN1D, ~1.00x (no measurable
            # effect) on CNNGRU/CNNTransformer. Kept regardless since it is
            # free either way - it does not change the forward/backward
            # computation or the trained weights at all (verified bit-for-bit
            # identical state_dict against the old code on fixed-seed dummy
            # data), only how/when the logged train_loss/train_acc are read.
            train_loss_sum = torch.zeros((), device=self.device)
            train_acc_sum  = torch.zeros((), device=self.device)

            for X_batch, y_batch in _shuffled_batches(X_tensor, y_tensor, batch_size, self.cfg.drop_last):
                X_batch, y_batch = self._batch_start(X_batch, y_batch)
                X_batch = adapter.transform(X_batch)
                optimizer.zero_grad()
                graphed = None
                if graphs is not None:
                    # Drop the previous batch's autograd graph first: a capture must not reuse its
                    # cached per-parameter grad accumulators (bound to the default stream).
                    loss = logits = None
                    graphed = graphs.train_step(X_batch, y_batch)
                if graphed is not None:
                    loss, logits = graphed  # backward already replayed, p.grad filled
                else:
                    with torch.amp.autocast('cuda', enabled=is_cuda):
                        loss, logits = self._train_loss(X_batch, y_batch, train_criterion)
                    scaler.scale(loss).backward()

                if self.cfg.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model_arch.parameters(),
                        max_norm=self.cfg.grad_clip,
                    )

                scaler.step(optimizer)
                scaler.update()
                for cb in self._step_callbacks:
                    cb.on_step_end(self.model_arch)
                train_loss_sum += loss.detach()
                hard = y_batch if y_batch.dim() == 1 else torch.argmax(y_batch, dim=1)
                train_acc_sum  += (torch.argmax(logits.detach(), dim=1) == hard).float().mean()

            train_loss = (train_loss_sum / n_batches).item()
            train_acc  = (train_acc_sum / n_batches).item()
            for cb in self._epoch_callbacks:
                cb.on_train_epoch_end(epoch, {'model': self.model_arch, 'X_train': X_tensor,
                                              'X_val': X_val_tensor if use_val else None, 'callbacks': self.callbacks})
            

            val_loss, val_acc = None, None
            if use_val:
                val_loss, val_acc = self._val_metrics(X_val_tensor, y_val_tensor, graphs)

            # scheduler step
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if use_val and val_loss is not None:
                        scheduler.step(val_loss)
                else:
                    scheduler.step()

            # Logged from values already computed: an extra forward here would update
            # batch-norm statistics and consume RNG, changing the trained model.
            if epoch == start_epoch:
                print(
                    f'  epoch {epoch}: train loss {train_loss:.4f}, L2: {self._l2_loss().item():.4f}, '
                    f'l2_scale: {self.cfg.l2_scale}, scheduler: {self.cfg.scheduler}'
                )

            logs: TrainingLogs = {
                'train_loss':      train_loss,
                'train_acc':       train_acc,
                'val_loss':        val_loss,
                'val_acc':         val_acc,
                'model_state':     self.model_arch.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scaler_state':    scaler.state_dict(),
                'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
                'label_encoder':   label_encoder,
                'callbacks':       self.callbacks,
            }

            # every callback sees the epoch, also after one asks to stop
            stopping = [cb.name for cb in self.callbacks if cb.on_epoch_end(epoch, logs)]
            if stopping:
                stopped_by = stopping[0]
                break

        if self._checkpoint is not None and epochs_run > start_epoch:
            self._checkpoint.save(epochs_run - 1, logs, stopped_by=stopped_by)
        best_epoch = self._restore_best_weights()
        best_optimizer_state = self._selector.best_optimizer_state if best_epoch is not None else None
        return FitOutcome(epochs_run, best_epoch, best_optimizer_state, stopped_by)

