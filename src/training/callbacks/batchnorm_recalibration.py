# src/training/callbacks/batchnorm_recalibration.py
from typing import ClassVar

import torch
import torch.nn as nn

from src.training.callbacks.callbacks import Callback, TrainContext
from src.training.callbacks.registry import register_callback


def recalibrate_batchnorm(model: nn.Module, X: torch.Tensor) -> None:
    """
    Recomputes the running statistics of every BatchNorm of model from the trials X (on the
    model's device): BatchNorm's own cumulative average over one pass, in parts of at most the
    eval size that interleave the trials (trial i in part i mod n_parts), so they do not depend
    on the trials' order. No gradients, only the BatchNorm layers in training mode, weights and
    modes restored afterwards; on a failure the statistics are restored too.
    """
    from src.training.trainer import EVAL_BATCH_SIZE

    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    if not norms:
        return
    modes = [(m, m.training) for m in model.modules()]
    momenta = [m.momentum for m in norms]
    weights = [(p, p.detach().clone()) for p in model.parameters()]
    statistics = [(b, b.clone()) for m in norms for b in m.buffers()]
    n_parts = max(1, -(-len(X) // EVAL_BATCH_SIZE))
    try:
        model.eval()
        for m in norms:
            m.reset_running_stats()
            m.momentum = None                  # cumulative average over the parts
            m.training = True
        with torch.no_grad():
            for i in range(n_parts):
                model(X[i::n_parts].contiguous() if n_parts > 1 else X)
    except BaseException:
        with torch.no_grad():
            for buffer, saved in statistics:
                buffer.copy_(saved)
        raise
    finally:
        with torch.no_grad():
            for p, saved in weights:
                p.copy_(saved)
        for m, momentum in zip(norms, momenta):
            m.momentum = momentum
        for m, training in modes:
            m.training = training


@register_callback
class BatchNormRecalibration(Callback):
    """
    After each epoch's training, recomputes the running statistics of every BatchNorm from the
    training trials as the evaluation sees them, so validation and the final model normalise
    real trials with statistics of real trials. For training whose batches have other statistics
    than real trials, e.g. mixup: a mixed batch has less variance.

    "As the evaluation sees them": each callback's eval_view (a random crop's fixed window, no
    mixing); trials that offline split steps added to the training set are kept.

    Computed by recalibrate_batchnorm: weights restored afterwards (a forward that renorms them
    leaves them as they were), so nothing random runs and training is unchanged, only the
    BatchNorm statistics differ. Cost: one forward pass of the training trials per epoch.
    """

    name: ClassVar[str] = 'batchnorm_recalibration'

    def on_train_epoch_end(self, epoch: int, context: TrainContext) -> None:
        model, X = context['model'], context['X_train']
        for cb in context['callbacks']:
            X = cb.eval_view(X)
        recalibrate_batchnorm(model, model.input_adapter.transform(X))

    def clone(self) -> 'BatchNormRecalibration':
        return BatchNormRecalibration()

    def to_dict(self) -> dict:
        return {}

    def __repr__(self) -> str:
        return 'BatchNormRecalibration()'
