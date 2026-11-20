# src/training/schedulers.py
import inspect
from typing import Any, Dict, Tuple, Type

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau

# name -> (scheduler class, the kwargs build_scheduler reads, with their defaults).
# Any other kwarg is ignored.
_SCHEDULER_REGISTRY: Dict[str, Tuple[Type[Any], Dict[str, Any]]] = {
    'cosine':  (CosineAnnealingLR, {'T_max': 100}),
    'step':    (StepLR, {'step_size': 50, 'gamma': 0.5}),
    'plateau': (ReduceLROnPlateau, {'mode': 'min', 'factor': 0.5, 'patience': 8, 'min_lr': 1e-5}),
}


def scheduler_signatures() -> Dict[str, Tuple[inspect.Parameter, ...]]:
    """Kwargs each scheduler name reads in build_scheduler: name, annotation, the default used here."""
    signatures: Dict[str, Tuple[inspect.Parameter, ...]] = {'none': ()}
    for name, (cls, defaults) in _SCHEDULER_REGISTRY.items():
        params = inspect.signature(cls).parameters
        signatures[name] = tuple(params[key].replace(default=default) for key, default in defaults.items())
    return signatures


def build_scheduler(optimizer: Optimizer, name: str, **kwargs):
    """Build learning rate scheduler by name."""
    if name == 'none' or name is None:
        return None
    if name not in _SCHEDULER_REGISTRY:
        raise ValueError(f'Unknown scheduler: {name}')
    cls, defaults = _SCHEDULER_REGISTRY[name]
    return cls(optimizer, **{key: kwargs.get(key, default) for key, default in defaults.items()})
