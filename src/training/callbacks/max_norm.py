# src/training/callbacks/max_norm.py
from dataclasses import dataclass
from typing import ClassVar, Optional

import torch
import torch.nn as nn

from src.training.callbacks.callbacks import Callback
from src.training.callbacks.registry import register_callback

_NORMALISATIONS = (nn.modules.batchnorm._NormBase, nn.LayerNorm, nn.GroupNorm)


@register_callback
@dataclass
class MaxNormConstraint(Callback):
    """
    After each optimizer step, the weight of every layer whose weight has two or more dimensions
    (normalisation layers excepted) is renormalised in place so that the weights of each of its
    output units (each slice along dimension 0) have an L2 norm of at most max_norm. The last such
    layer, in the order of model.modules(), gets last_max_norm instead, when given. The initial
    weights are left as they are. braindecode's MaxNormDefaultConstraint: max_norm=2,
    last_max_norm=0.5.
    """

    name: ClassVar[str] = 'max_norm'

    max_norm:      float           = 2.0
    last_max_norm: Optional[float] = 0.5

    def __post_init__(self):
        if not self.max_norm > 0 or (self.last_max_norm is not None and not self.last_max_norm > 0):
            raise ValueError(f'max_norm and last_max_norm must be > 0, got {self.max_norm} and {self.last_max_norm}.')

    def on_step_end(self, model: nn.Module) -> None:
        weights = [m.weight for m in model.modules() if not isinstance(m, _NORMALISATIONS)
                   and isinstance(getattr(m, 'weight', None), torch.Tensor) and m.weight.dim() >= 2]
        with torch.no_grad():
            for i, weight in enumerate(weights):
                last = i == len(weights) - 1 and self.last_max_norm is not None
                weight.copy_(torch.renorm(weight, 2, 0, self.last_max_norm if last else self.max_norm))

    def clone(self) -> 'MaxNormConstraint':
        return MaxNormConstraint(self.max_norm, self.last_max_norm)

    def to_dict(self) -> dict:
        return {'max_norm': self.max_norm, 'last_max_norm': self.last_max_norm}
