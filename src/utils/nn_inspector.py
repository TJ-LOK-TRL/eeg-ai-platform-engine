# src/utils/nn_inspector.py
"""
nn_inspector — introspection utilities for torch.nn layers.

Four capabilities:
  1. Discovery   : enumerate all concrete layers in torch.nn
  2. Params      : get constructor parameters with types and defaults
  3. Dry-run     : forward a dummy tensor to infer output shape
  4. Smart build : instantiate a layer with auto-injected input dimension

Coverage: 100% of torch.nn layers, including:
  - Multi-input layers (Bilinear, MHA, Transformer, MaxUnpool, …) via
    _DRY_RUN_OVERRIDE — convention described per-layer in the dict
  - Layers with Module-type constructor args (TransformerEncoder/Decoder) via
    _BUILD_OVERRIDE — sub-layers are auto-constructed from in_shape
  - C-backed RNNs (LSTM/GRU/RNN) via _KNOWN_INPUT_SIZE_CLASSES
  - Integer-index layers (Embedding, EmbeddingBag) via long dtype

Used by:
  - src/models/fragment/ (Level-1 AutoBlock primitives)
  - src/registry/        (shape validation)
  - Future YAML config and visual UI
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, Type

import torch
import torch.nn as nn


# ── Public types ──────────────────────────────────────────────────────────────

InShape = Tuple[int, ...]   # shape WITHOUT batch dim, e.g. (22, 1125)


@dataclass
class ParamInfo:
    """Describes one constructor parameter of an nn.Module layer."""
    name:      str
    type_hint: Any
    default:   Any
    required:  bool


@dataclass
class LayerInfo:
    """Full introspection result for one nn layer class."""
    name:   str
    cls:    Type[nn.Module]
    params: List[ParamInfo]


class ShapeInferenceError(RuntimeError):
    """Raised when the dry-run forward pass fails."""


# ── Internal device helper (defined early — used by override functions below) ──

def _layer_device(layer: nn.Module) -> torch.device:
    try:
        return next(layer.parameters()).device
    except StopIteration:
        return torch.device('cpu')


# ── Input-dimension param detection ──────────────────────────────────────────
#
# Regex for "in*_" prefix family:
#   in_   → in_features, in_channels, in_planes
#   in1_  → in1_features  (nn.Bilinear first input)
#   in2_  → in2_features  (nn.Bilinear second input)
#   input_→ input_size    (RNNCells)
#
# Exact names:
#   num_features     BatchNorm, InstanceNorm, SyncBatchNorm
#   num_channels     GroupNorm
#   embed_dim        MultiheadAttention
#   d_model          TransformerEncoderLayer / TransformerDecoderLayer
#   normalized_shape LayerNorm, RMSNorm
#
# Extraction rule:
#   "channel"/"plane" in name, or name == "num_features" → s[0]  (channel axis)
#   name == "normalized_shape"                           → [s[-1]]
#   else                                                 → s[-1]  (feature/time)
#
# C-backed RNN base classes (LSTM, GRU, RNN): inspect returns no params.
# input_size is injected explicitly via _KNOWN_INPUT_SIZE_CLASSES.

_INPUT_DIM_PREFIX_RE: re.Pattern = re.compile(r'^in\d*_|^input_')

_INPUT_DIM_EXACT: frozenset = frozenset({
    'num_features', 'num_channels',
    'embed_dim', 'd_model',
    'normalized_shape',
})

_KNOWN_INPUT_SIZE_CLASSES: frozenset = frozenset({nn.LSTM, nn.GRU, nn.RNN})


def _is_input_dim_param(name: str) -> bool:
    return bool(_INPUT_DIM_PREFIX_RE.match(name)) or name in _INPUT_DIM_EXACT


def _extract_input_dim(name: str, in_shape: InShape) -> Any:
    if 'channel' in name or 'plane' in name or name == 'num_features':
        return in_shape[0]          # channel dim — always first non-batch axis
    if name == 'normalized_shape':
        return [in_shape[-1]]       # LayerNorm expects a list
    return in_shape[-1]             # feature / time / last dim


# ── Long-input layers (integer indices, not float activations) ────────────────

_LONG_INPUT_LAYERS: tuple = (nn.Embedding, nn.EmbeddingBag)


# ── Multi-input dry-run overrides ─────────────────────────────────────────────
# Layers whose forward() requires more than one tensor.
# Signature: (layer: nn.Module, dummy: Tensor) -> Tensor
# `dummy` is always (1, *in_shape) — already on the right device/dtype.

def _bilinear_forward(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # x has shape (1, *spatial, in1_features); build x2 with in2_features
    x2 = torch.zeros(*x.shape[:-1], m.in2_features, dtype=x.dtype, device=x.device)
    return m(x, x2)


def _maxunpool_forward(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # indices can be all-zero: output shape is computed from kernel/stride, not index values
    return m(x, torch.zeros_like(x, dtype=torch.long))


def _nllloss2d_forward(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # x is (N, C, H, W) log-probs; target is (N, H, W) long class labels
    target = torch.zeros(x.shape[0], *x.shape[2:], dtype=torch.long, device=x.device)
    return m(x, target)


_DRY_RUN_OVERRIDE: Dict[type, Callable[[nn.Module, torch.Tensor], torch.Tensor]] = {
    # Bilinear: in1 and in2 may differ — use actual layer attributes
    nn.Bilinear:                _bilinear_forward,
    # Similarity layers: both inputs identical (shape inference is input-shape-based)
    nn.CosineSimilarity:        lambda m, x: m(x, x),
    nn.PairwiseDistance:        lambda m, x: m(x, x),
    # Self-attention: Q = K = V = same tensor; return attention output, drop weights
    nn.MultiheadAttention:      lambda m, x: m(x, x, x)[0],
    # Encoder-decoder with src = tgt (self-mode)
    nn.Transformer:             lambda m, x: m(x, x),
    nn.TransformerDecoder:      lambda m, x: m(x, x),
    nn.TransformerDecoderLayer: lambda m, x: m(x, x),
    # MaxUnpool: zero indices → shape determined by kernel/stride formula only
    nn.MaxUnpool1d:             _maxunpool_forward,
    nn.MaxUnpool2d:             _maxunpool_forward,
    nn.MaxUnpool3d:             _maxunpool_forward,
    # EmbeddingBag expects 2D input (bags, seq_len); remove the +1 batch dim we added
    nn.EmbeddingBag:            lambda m, x: m(x[0]),
    # NLLLoss2d: forward(log_probs, target)
    nn.NLLLoss2d:               _nllloss2d_forward,
}


# ── Construction overrides for layers with Module-type constructor args ────────
# TransformerEncoder/Decoder require an encoder/decoder layer instance.
# If caller does not supply one, it is auto-built from in_shape.

def _best_nhead(d_model: int) -> int:
    for n in (8, 4, 2, 1):
        if d_model % n == 0:
            return n
    return 1


def _build_transformer_encoder(in_shape: InShape, kw: Dict[str, Any]) -> nn.Module:
    d_model  = in_shape[-1]
    nhead    = kw.pop('nhead', _best_nhead(d_model))
    raw_sub  = kw.pop('encoder_layer', None)
    sub      = raw_sub if isinstance(raw_sub, nn.Module) else \
               nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
    nlayers  = kw.pop('num_layers', 1)
    return nn.TransformerEncoder(encoder_layer=sub, num_layers=nlayers, **kw)


def _build_transformer_decoder(in_shape: InShape, kw: Dict[str, Any]) -> nn.Module:
    d_model  = in_shape[-1]
    nhead    = kw.pop('nhead', _best_nhead(d_model))
    raw_sub  = kw.pop('decoder_layer', None)
    sub      = raw_sub if isinstance(raw_sub, nn.Module) else \
               nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead)
    nlayers  = kw.pop('num_layers', 1)
    return nn.TransformerDecoder(decoder_layer=sub, num_layers=nlayers, **kw)


_BUILD_OVERRIDE: Dict[type, Callable[[InShape, Dict[str, Any]], nn.Module]] = {
    nn.TransformerEncoder: _build_transformer_encoder,
    nn.TransformerDecoder: _build_transformer_decoder,
}


# ── Layer discovery filters ───────────────────────────────────────────────────

_EXCLUDE_EXACT = {
    'Module', 'Container',
    'Sequential', 'ModuleList', 'ModuleDict',
    'ParameterList', 'ParameterDict',
    'DataParallel',
    'RNNBase', 'RNNCellBase',
}

_LOSS_SUFFIX = 'Loss'
_LAZY_PREFIX = 'Lazy'


# ── Discovery ─────────────────────────────────────────────────────────────────

def get_all_nn_layers(
    *,
    include_losses:      bool = False,
    include_lazy:        bool = False,
    include_containers:  bool = False,
) -> Dict[str, Type[nn.Module]]:
    """
    Return all concrete, instantiable torch.nn layer classes.

    Parameters
    ----------
    include_losses     : Include loss functions (CrossEntropyLoss, etc.)
    include_lazy       : Include Lazy* variants (LazyLinear, LazyConv1d, etc.)
    include_containers : Include container modules (Sequential, ModuleList, etc.)

    Returns
    -------
    Dict mapping class name -> class, alphabetically sorted.
    """
    result: Dict[str, Type[nn.Module]] = {}

    for name, cls in inspect.getmembers(nn, inspect.isclass):
        if not (inspect.isclass(cls) and issubclass(cls, nn.Module)):
            continue
        if cls is nn.Module:
            continue
        if name.startswith('_'):
            continue
        if name in _EXCLUDE_EXACT:
            continue
        if not include_containers and name in {'Sequential', 'ModuleList', 'ModuleDict',
                                                'ParameterList', 'ParameterDict'}:
            continue
        if not include_losses and name.endswith(_LOSS_SUFFIX):
            continue
        if not include_lazy and name.startswith(_LAZY_PREFIX):
            continue

        result[name] = cls

    return dict(sorted(result.items()))


# ── Param introspection ───────────────────────────────────────────────────────

def get_layer_params(cls: Type[nn.Module]) -> List[ParamInfo]:
    """
    Return constructor parameters for a torch.nn layer class.

    Excludes 'self', *args, and **kwargs.

    Notes
    -----
    C-backed classes (nn.LSTM, nn.GRU, nn.RNN) expose no named parameters via
    inspect — they return an empty list here.  build_layer handles them via
    _KNOWN_INPUT_SIZE_CLASSES.
    """
    try:
        sig = inspect.signature(cls.__init__)
    except (ValueError, TypeError):
        return []

    result: List[ParamInfo] = []
    for name, param in sig.parameters.items():
        if name == 'self':
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        result.append(ParamInfo(
            name=      name,
            type_hint= param.annotation,
            default=   param.default,
            required=  param.default is inspect.Parameter.empty,
        ))
    return result


def layer_info(cls: Type[nn.Module]) -> LayerInfo:
    """Return a LayerInfo combining class name, class, and all params."""
    return LayerInfo(name=cls.__name__, cls=cls, params=get_layer_params(cls))


def describe_all(**kwargs) -> Dict[str, LayerInfo]:
    """
    Return LayerInfo for every layer returned by get_all_nn_layers(**kwargs).
    Useful for generating documentation or powering a visual UI.
    """
    return {name: layer_info(cls) for name, cls in get_all_nn_layers(**kwargs).items()}


# ── Shape inference (dry-run) ─────────────────────────────────────────────────

def infer_output_shape(layer: nn.Module, in_shape: InShape) -> InShape:
    """
    Infer the output shape of a layer via a dry-run forward pass.

    Creates a zero-filled dummy tensor of shape (1, *in_shape), runs it
    through the layer in eval mode with no_grad, and returns the output
    shape WITHOUT the batch dimension.

    Multi-input layers are handled transparently via _DRY_RUN_OVERRIDE:
      - Bilinear: separate dummies for in1_features and in2_features
      - MHA / Transformer: self-attention mode (Q=K=V)
      - MaxUnpool: zero indices
      - EmbeddingBag: 2D input mode (bags × seq_len)

    Parameters
    ----------
    layer    : An instantiated nn.Module.
    in_shape : Input shape WITHOUT batch dim.

    Returns
    -------
    Output shape WITHOUT batch dim.

    Raises
    ------
    ShapeInferenceError
        If the forward pass raises any exception.
    """
    try:
        device = _layer_device(layer)
        dtype  = torch.long if isinstance(layer, _LONG_INPUT_LAYERS) else torch.float32
        dummy  = torch.zeros(1, *in_shape, dtype=dtype, device=device)

        was_training = layer.training
        layer.eval()
        with torch.no_grad():
            forward_fn = _DRY_RUN_OVERRIDE.get(type(layer))
            out = forward_fn(layer, dummy) if forward_fn else layer(dummy)
        if was_training:
            layer.train()

        if isinstance(out, (tuple, list)):
            out = out[0]
        return tuple(out.shape[1:])

    except Exception as exc:
        raise ShapeInferenceError(
            f'{type(layer).__name__} | in_shape={in_shape} -> {exc}'
        ) from exc


# ── Smart construction ────────────────────────────────────────────────────────

def build_layer(
    cls:      Type[nn.Module],
    in_shape: InShape,
    **kwargs: Any,
) -> nn.Module:
    """
    Instantiate a torch.nn layer, auto-injecting the input-dimension
    constructor parameter from in_shape when it is required and not
    supplied by the caller.

    Layers with Module-type constructor args (TransformerEncoder, TransformerDecoder)
    are handled via _BUILD_OVERRIDE — their sub-layers are auto-constructed.

    Parameters
    ----------
    cls      : torch.nn layer class.
    in_shape : Input shape WITHOUT batch dim.
    **kwargs : Remaining constructor parameters.

    Examples
    --------
    >>> build_layer(nn.Linear, (512,), out_features=64)
    Linear(in_features=512, out_features=64, bias=True)

    >>> build_layer(nn.Conv2d, (22, 32, 32), out_channels=32, kernel_size=3, padding=1)
    Conv2d(22, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))

    >>> build_layer(nn.LSTM, (512,), hidden_size=256)
    LSTM(512, 256)

    >>> build_layer(nn.TransformerEncoder, (512,), num_layers=2)
    TransformerEncoder(...)

    >>> build_layer(nn.Bilinear, (512,), in2_features=256, out_features=64)
    Bilinear(in1_features=512, in2_features=256, out_features=64, bias=True)
    """
    kw = dict(kwargs)

    if cls in _BUILD_OVERRIDE:
        return _BUILD_OVERRIDE[cls](in_shape, kw)

    if cls in _KNOWN_INPUT_SIZE_CLASSES and 'input_size' not in kw:
        kw['input_size'] = in_shape[-1]

    for p in get_layer_params(cls):
        if _is_input_dim_param(p.name) and p.name not in kw and p.required:
            kw[p.name] = _extract_input_dim(p.name, in_shape)

    return cls(**kw)


def injected_params(cls: Type[nn.Module]) -> Optional[FrozenSet[str]]:
    """
    Constructor parameters build_layer() can fill from the input shape, so a
    config does not have to give them. None for layers built by a dedicated
    override (TransformerEncoder/Decoder), whose constructor is not called
    with the config's parameters as they are.
    """
    if cls in _BUILD_OVERRIDE:
        return None
    names = {p.name for p in get_layer_params(cls) if _is_input_dim_param(p.name)}
    if cls in _KNOWN_INPUT_SIZE_CLASSES:
        names.add('input_size')
    return frozenset(names)


# ── Convenience ───────────────────────────────────────────────────────────────

def build_and_infer(
    cls:      Type[nn.Module],
    in_shape: InShape,
    **kwargs: Any,
) -> Tuple[nn.Module, InShape]:
    """Build a layer and immediately infer its output shape. Returns (layer, out_shape)."""
    layer     = build_layer(cls, in_shape, **kwargs)
    out_shape = infer_output_shape(layer, in_shape)
    return layer, out_shape
