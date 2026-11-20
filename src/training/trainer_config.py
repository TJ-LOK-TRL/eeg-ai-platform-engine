from dataclasses import dataclass, field, fields as dc_fields
from typing import Any, Dict, List, Literal, Optional, TypedDict, Union

from src.training.callbacks import (
    Callback,
    EarlyStoppingCallback,
    LoggerCallback,
    ModelSelectionCallback,
    get_callback_class,
)

OptimizerName = Literal['adam', 'adamw', 'sgd', 'rmsprop']
SchedulerName = Literal['none', 'cosine', 'step', 'plateau']


# the keys of a parameter group that choose its parameters; every other key is an optimizer option
PARAM_GROUP_SELECTORS = ('match', 'ndim', 'module')


class ParamGroupOverride(TypedDict, total=False):
    """
    One optimizer parameter group. Its parameters are those that meet every selector it gives
    (at least one):
      match:  a regex searched in the parameter's name;
      ndim:   the parameter's number of dimensions, or a list of them (1: the biases and the
              scales and shifts of normalisation layers);
      module: the class name of the layer that holds the parameter, or a list of names; the
              layer's base classes count too (e.g. '_BatchNorm' for every BatchNorm);
    a parameter goes to the first group it meets, the others to a default group. Every other key
    is an option of the chosen optimizer for that group (lr, weight_decay or any optimizer_kwargs
    name). A plain dict at runtime.
    """
    match:  str
    ndim:   Union[int, List[int]]
    module: Union[str, List[str]]


@dataclass
class TrainerConfig:
    """
    Serializable trainer configuration.

    The 'callbacks' field accepts either:
      - List[Callback]  (direct construction)
      - Dict[str, dict] (from YAML/ObjectBuilder, normalized in __post_init__)
    """
    n_epochs: int = 200
    batch_size: int = 64
    drop_last: bool = False     # each epoch, skip the last batch when it has fewer than batch_size trials
    lr: float = 1e-3
    label_smoothing: float = 0.0
    loss_scale: float = 1.0
    l2_scale: float = 0.0
    grad_clip: float = 0.0
    weight_decay: float = 0.0
    scheduler: SchedulerName = 'none'
    scheduler_kwargs: Dict[str, Any] = field(default_factory=dict)
    optimizer: OptimizerName = 'adam'
    optimizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    param_group_overrides: Optional[List[ParamGroupOverride]] = None
    callbacks: List[Callback] = field(
        default_factory=lambda: [LoggerCallback(), EarlyStoppingCallback()]
    )

    def __post_init__(self):
        if isinstance(self.callbacks, dict):
            self.callbacks = [
                get_callback_class(name)(**kwargs)
                for name, kwargs in self.callbacks.items()
            ]
        names = [cb.name for cb in self.callbacks]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate callback types in config: {names}")
        selecting = [cb.name for cb in self.callbacks if isinstance(cb, ModelSelectionCallback)]
        if len(selecting) > 1:
            raise ValueError(f'Only one callback may select the model the run ends with, got {selecting}.')
        for group in self.param_group_overrides or []:
            if not any(key in group for key in PARAM_GROUP_SELECTORS):
                raise ValueError(f'A parameter group needs at least one of {list(PARAM_GROUP_SELECTORS)} to choose '
                                 f'its parameters, got {group}.')

    def build_callbacks(self) -> List[Callback]:
        return [cb.clone() for cb in self.callbacks]

    def to_dict(self) -> dict:
        d = {
            f.name: getattr(self, f.name)
            for f in dc_fields(self)
            if f.name != 'callbacks'
        }
        d['callbacks'] = {cb.name: cb.to_dict() for cb in self.callbacks}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> 'TrainerConfig':
        d = d.copy()
        valid = {f.name for f in dc_fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})
