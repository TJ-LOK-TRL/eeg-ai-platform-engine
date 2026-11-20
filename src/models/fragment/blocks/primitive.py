# src/models/fragment/blocks/primitive.py
"""
LayerBlock: Level 1 → Level 2 bridge.

Wraps any torch.nn layer class as an AutoBlock.  Input dimension is
auto-injected by build_layer; output shape is inferred by dry-run.
No manual out_dim formulas needed. Optional, per layer:
    init        : initialise the layer's weight with a torch.nn.init function
                  (by name, e.g. 'xavier_uniform', or {name: {kwargs}}), bias set to 0
    max_norm    : constrain the weights (renormalised per output unit before every forward pass)
    regularizer : add an L1 and/or L2 penalty on the weight to the training loss,
                  {l1: a, l2: b} -> a * sum(|W|) + b * sum(W^2), exposed as the layer's aux_loss()
"""

from __future__ import annotations

from functools import partial
import inspect
from typing import Annotated, Any, Callable, Dict, FrozenSet, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
from torch.nn.utils import parametrize
from torch.nn.utils.weight_norm import WeightNorm

from src.registry.spec_check import SpecCheck
from src.utils.nn_inspector import InShape, build_layer, infer_output_shape, injected_params

# torch.nn.init's in-place functions, by name without the trailing underscore.
INIT_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    name[:-1]: getattr(nn.init, name)
    for name in dir(nn.init)
    if name.endswith('_') and not name.startswith('_') and callable(getattr(nn.init, name))
}
REGULARIZER_KEYS = ('l1', 'l2')


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_init_spec(value: Any, path: str, checker: Any) -> None:
    """Static check of an InitSpec (see SpecCheck)."""
    from src.registry.object_checker import did_you_mean, join_path, yaml_type_name
    if isinstance(value, str):
        name, kwargs = value, {}
    elif isinstance(value, dict) and len(value) == 1 and isinstance(next(iter(value.values())), (dict, type(None))):
        name, kwargs = next(iter(value.items()))
        kwargs = kwargs or {}
    else:
        checker.issues.error(path, 'invalid_type',
                             f'init must be a torch.nn.init function name or {{name: {{kwargs}}}}, got {yaml_type_name(value)}.')
        return
    if name not in INIT_FUNCTIONS:
        checker.issues.error(path, 'invalid_value', f'Unknown init {name!r}.{did_you_mean(str(name), INIT_FUNCTIONS)}')
        return
    if kwargs:
        checker.check_params(INIT_FUNCTIONS[name], kwargs, join_path(path, str(name)),
                             runtime_params={'tensor', 'generator'}, owner_name=f'init {name!r}')


def _check_regularizer_spec(value: Any, path: str, checker: Any) -> None:
    """Static check of a RegularizerSpec (see SpecCheck)."""
    from src.registry.object_checker import did_you_mean, join_path, yaml_type_name
    if not isinstance(value, dict):
        checker.issues.error(path, 'invalid_type',
                             f"regularizer must be a mapping with 'l1' and/or 'l2', e.g. {{l2: 0.01}}, got {yaml_type_name(value)}.")
        return
    if not value:
        checker.issues.error(path, 'invalid_value', "regularizer is empty: give 'l1' and/or 'l2', e.g. {l2: 0.01}.")
        return
    for key, item in value.items():
        item_path = join_path(path, str(key))
        if key not in REGULARIZER_KEYS:
            checker.issues.error(item_path, 'unknown_param',
                                 f'regularizer has no key {key!r}. Accepted: {list(REGULARIZER_KEYS)}.{did_you_mean(str(key), REGULARIZER_KEYS)}')
        elif _is_number(item) and item < 0:
            checker.issues.error(item_path, 'invalid_value', f'regularizer {key} must be non-negative, got {item}.')
        elif not _is_number(item) and not (isinstance(item, str) and item[:1] in '$='):
            checker.check_value(item, float, item_path)


def _check_positive(value: Any, path: str, checker: Any) -> None:
    """Static check of a PositiveFloat (see SpecCheck)."""
    if _is_number(value) and value <= 0:
        checker.issues.error(path, 'invalid_value', f'Must be positive, got {value}.')


# A weight initialisation: a torch.nn.init function name ('xavier_uniform'), or {name: {kwargs}}.
InitSpec = Annotated[Union[str, Dict[str, Dict[str, Any]]], SpecCheck(_check_init_spec)]
# A weight penalty: {'l1': a, 'l2': b}, either key optional.
RegularizerSpec = Annotated[Dict[str, float], SpecCheck(_check_regularizer_spec)]
PositiveFloat = Annotated[float, SpecCheck(_check_positive)]


def resolve_init(spec: InitSpec) -> Tuple[Callable[..., Any], Dict[str, Any]]:
    """(init function, kwargs) of an InitSpec; ValueError when the name or a kwarg is unknown."""
    if isinstance(spec, str):
        name, kwargs = spec, {}
    elif isinstance(spec, dict) and len(spec) == 1:
        name, kwargs = next(iter(spec.items()))
        kwargs = dict(kwargs or {})
    else:
        raise ValueError(f"init must be a torch.nn.init function name or {{name: {{kwargs}}}}, got {spec!r}.")
    if name not in INIT_FUNCTIONS:
        raise ValueError(f'Unknown init {name!r}. Available: {sorted(INIT_FUNCTIONS)}.')
    function = INIT_FUNCTIONS[name]
    accepted = set(inspect.signature(function).parameters) - {'tensor'}
    unknown  = sorted(set(kwargs) - accepted)
    if unknown:
        raise ValueError(f'init {name!r} has no parameter {unknown}. Accepted: {sorted(accepted)}.')
    return function, kwargs


def check_regularizer(spec: RegularizerSpec) -> None:
    """ValueError unless spec is {'l1': a, 'l2': b} (at least one key) with non-negative numbers."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"regularizer must be a mapping with 'l1' and/or 'l2', got {spec!r}.")
    unknown = sorted(set(spec) - set(REGULARIZER_KEYS))
    if unknown:
        raise ValueError(f'regularizer has no key {unknown}. Accepted: {list(REGULARIZER_KEYS)}.')
    for key, value in spec.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f'regularizer {key} must be a non-negative number, got {value!r}.')


class WeightPenalty:
    """l1 * sum(|W|) + l2 * sum(W^2) of layer.weight, read at every call; zero coefficients are skipped."""

    def __init__(self, layer: nn.Module, l1: float = 0.0, l2: float = 0.0) -> None:
        self.layer = layer
        self.l1    = l1
        self.l2    = l2

    def __call__(self) -> torch.Tensor:
        weight = self.layer.weight
        # weight.new_zeros, not torch.tensor(0.0): no host->device copy, so it is allowed inside a CUDA graph capture.
        loss = weight.new_zeros(())
        if self.l1:
            loss = loss + self.l1 * weight.abs().sum()
        if self.l2:
            loss = loss + self.l2 * weight.square().sum()
        return loss

    def __deepcopy__(self, memo: Dict[int, Any]) -> 'WeightPenalty':
        # Copied together with its layer (the layer is already in memo): follow the copy.
        # Copied alone, e.g. in a snapshot of the layer's attributes: keep following the live layer.
        return WeightPenalty(memo.get(id(self.layer), self.layer), self.l1, self.l2)


# Set on a layer that already has its init, so a wider default applied later leaves it alone.
EXPLICIT_INIT_ATTR = '_explicit_init'


def initialize_layer(layer: nn.Module, spec: InitSpec) -> None:
    """
    Apply an InitSpec to layer.weight and set layer.bias, if any, to 0.
    Under weight normalisation layer.weight is recomputed from a direction and a norm on
    every forward pass, so those are set instead: the effective weight is the init's.
    """
    function, kwargs = resolve_init(spec)
    with torch.no_grad():
        norm = _weight_norm_hook(layer)
        if parametrize.is_parametrized(layer, 'weight'):
            weight = torch.empty_like(layer.weight)
            function(weight, **kwargs)
            layer.weight = weight                    # stored through the parametrization's right_inverse
        elif norm is not None:
            function(layer.weight_v, **kwargs)
            layer.weight_g.copy_(torch.norm_except_dim(layer.weight_v, 2, norm.dim))
            layer.weight = norm.compute_weight(layer)
        else:
            function(layer.weight, **kwargs)
        if getattr(layer, 'bias', None) is not None:
            layer.bias.zero_()


def _weight_norm_hook(layer: nn.Module) -> Optional[WeightNorm]:
    """The forward pre-hook that recomputes layer.weight from weight_g and weight_v, if any."""
    return next((h for h in layer._forward_pre_hooks.values() if isinstance(h, WeightNorm) and h.name == 'weight'), None)


def apply_default_init(module: nn.Module, spec: InitSpec, mark: bool = True) -> None:
    """
    Apply an InitSpec to every submodule of module (module included) whose weight has 2 or
    more dimensions (convs, linear, embeddings; not normalisation layers) and that has no
    init of its own yet, in module.modules() order. With mark, each one is then marked as
    initialised, so a later, wider default leaves it alone; the widest default needs no mark.
    """
    for layer in module.modules():
        weight = getattr(layer, 'weight', None)
        if isinstance(weight, torch.Tensor) and weight.dim() >= 2 and not getattr(layer, EXPLICIT_INIT_ATTR, False):
            initialize_layer(layer, spec)
            if mark:
                setattr(layer, EXPLICIT_INIT_ATTR, True)


class LayerBlock:
    """
    Wrap any nn.* layer class as a transparent AutoBlock.

    The input-dimension constructor parameter (in_features, in_channels,
    num_features, d_model, …) is auto-injected from in_shape by Level 1.
    Output shape is inferred once via a dry-run forward pass and cached.

    Parameters
    ----------
    layer_cls : Any torch.nn layer class.
    max_norm  : Optional L2 bound on each output unit's weights (needs a 'weight').
    init      : Optional torch.nn.init function for the weight, by name or {name: {kwargs}};
                the bias, if any, is set to 0 (needs a 'weight').
    regularizer : Optional {l1: a, l2: b} penalty on the weight (not the bias), added to the
                training loss as is: a * sum(|W|) + b * sum(W^2) (needs a 'weight').
    **kwargs  : Constructor parameters that are NOT the input dimension.
                (kernel_size, out_channels, out_features, hidden_size, …)

    Examples
    --------
    >>> LayerBlock(nn.Linear, out_features=64)
    >>> LayerBlock(nn.Linear, out_features=4, regularizer={'l2': 0.01})
    >>> LayerBlock(nn.Conv1d, out_channels=32, kernel_size=3, padding=1)
    >>> LayerBlock(nn.BatchNorm1d)
    >>> LayerBlock(nn.ReLU)
    >>> LayerBlock(nn.Dropout, p=0.3)
    >>> LayerBlock(nn.LSTM, hidden_size=128, batch_first=True)
    """

    def __init__(
        self,
        layer_cls:   Type[nn.Module],
        max_norm:    Optional[PositiveFloat]   = None,
        init:        Optional[InitSpec]        = None,
        regularizer: Optional[RegularizerSpec] = None,
        **kwargs:    Any,
    ) -> None:
        if max_norm is not None and max_norm <= 0:
            raise ValueError(f'max_norm must be positive, got {max_norm}.')
        if init is not None:
            resolve_init(init)
        if regularizer is not None:
            check_regularizer(regularizer)
        self.layer_cls   = layer_cls
        self.max_norm    = max_norm
        self.init        = init
        self.regularizer = regularizer
        self.kwargs      = kwargs
        self._shape_cache: dict = {}

    @classmethod
    def kwargs_target(cls, args: Dict[str, Any]) -> Optional[Tuple[Type[nn.Module], FrozenSet[str]]]:
        """
        Where **kwargs go, given the other constructor arguments: the layer class,
        and the parameters build() fills from the input shape. None when unknown.
        """
        layer_cls = args.get('layer_cls')
        if not (inspect.isclass(layer_cls) and issubclass(layer_cls, nn.Module)):
            return None
        injected = injected_params(layer_cls)
        return None if injected is None else (layer_cls, injected)

    def build(self, in_shape: InShape) -> nn.Module:
        layer = build_layer(self.layer_cls, in_shape, **self.kwargs)
        options = [name for name in ('init', 'max_norm', 'regularizer') if getattr(self, name) is not None]
        if options and not isinstance(getattr(layer, 'weight', None), torch.Tensor):
            raise ValueError(f"{options[0]} needs a layer with a 'weight'; {self.layer_cls.__name__} has none.")
        if self.init is not None:
            initialize_layer(layer, self.init)
            setattr(layer, EXPLICIT_INIT_ATTR, True)
        if self.max_norm is not None:
            layer.register_forward_pre_hook(partial(_renorm_weight, max_norm=self.max_norm))
        if self.regularizer is not None:
            if hasattr(layer, 'aux_loss'):
                raise ValueError(f'regularizer: {self.layer_cls.__name__} already defines aux_loss.')
            layer.aux_loss = WeightPenalty(layer, **self.regularizer)
        return layer

    def out_shape(self, in_shape: InShape) -> InShape:
        if in_shape not in self._shape_cache:
            layer = self.build(in_shape)
            self._shape_cache[in_shape] = infer_output_shape(layer, in_shape)
        return self._shape_cache[in_shape]

    def __repr__(self) -> str:
        options = {'max_norm': self.max_norm, 'init': self.init, 'regularizer': self.regularizer}
        kwargs  = {**self.kwargs, **{k: v for k, v in options.items() if v is not None}}
        kw = ', '.join(f'{k}={v!r}' for k, v in kwargs.items())
        sep = ', ' if kw else ''
        return f'LayerBlock({self.layer_cls.__name__}{sep}{kw})'


def _renorm_weight(module: nn.Module, args: Tuple[Any, ...], max_norm: float) -> None:
    """Forward pre-hook: rescale every output unit's weights (dim 0) to an L2 norm of at most max_norm."""
    with torch.no_grad():
        module.weight.copy_(torch.renorm(module.weight, p=2, dim=0, maxnorm=max_norm))
