# src/training/optimizers.py
import inspect
from typing import Dict, FrozenSet, Tuple, Type

import torch
from torch.optim import Optimizer


_OPTIMIZER_REGISTRY: Dict[str, Type[Optimizer]] = {
    'adam':    torch.optim.Adam,
    'adamw':   torch.optim.AdamW,
    'sgd':     torch.optim.SGD,
    'rmsprop': torch.optim.RMSprop,
}

# Constructor arguments build_optimizer() sets itself, so never part of its **kwargs.
OPTIMIZER_FIXED_ARGS: FrozenSet[str] = frozenset({'params', 'lr', 'weight_decay'})


def get_optimizer_class(name: str) -> Type[Optimizer]:
    if name not in _OPTIMIZER_REGISTRY:
        raise ValueError(f'Unknown optimizer: {name!r}. Available: {list(_OPTIMIZER_REGISTRY.keys())}')
    return _OPTIMIZER_REGISTRY[name]


def optimizer_signatures() -> Dict[str, Tuple[inspect.Parameter, ...]]:
    """Keyword arguments each optimizer accepts in build_optimizer(**kwargs): name, annotation, default."""
    return {
        name: tuple(
            p for p in inspect.signature(cls).parameters.values()
            if p.name not in OPTIMIZER_FIXED_ARGS and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )
        for name, cls in _OPTIMIZER_REGISTRY.items()
    }


def param_group_options(name: str) -> FrozenSet[str]:
    """Options a parameter group of this optimizer can override (lr, weight_decay and its kwargs)."""
    return frozenset({'lr', 'weight_decay'} | {p.name for p in optimizer_signatures()[name]})


def build_optimizer(
    params,
    name: str,
    lr: float,
    weight_decay: float = 0.0,
    **kwargs,
) -> Optimizer:
    return get_optimizer_class(name)(
        params,
        lr=lr,
        weight_decay=weight_decay,
        **kwargs,
    )
