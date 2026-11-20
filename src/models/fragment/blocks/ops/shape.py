# src/models/fragment/blocks/ops/shape.py
"""
Shape-transformation AutoBlocks — restructure tensor dimensions, no learned parameters.

Pure-torch primitives:
    Permute(dims)                        — reorder dimensions
    Select(dim, index)                   — pick one index along a dim, collapsing it
    Reduce(dim, mode)                    — aggregate one dim (mean/max/sum/last/first)
    Reshape(shape)                       — arbitrary reshape; -1 infers the missing size

Einops-based ops (multi-axis, pattern string — all three expose the einops API directly):
    EinopsEinopsRearrange(pattern, **axes)     — merge/split/transpose dims
    EinopsReduce(pattern, mode, **axes)  — aggregate multiple dims in one step
    EinopsRepeat(pattern, **axes)        — tile/expand dims (e.g. positional encoding)
    TensorShapeExpr(pattern, **axes)     — alias for EinopsEinopsRearrange; clearer when the
                                           pattern comes from a YAML/JSON config

All of these restructure tensor dimensions but do not change values.
out_shape() is computed via a dry-run for einops ops — no manual shape annotation needed.
For the visual block system: each class here = one palette node in the "Shape" group.
"""
from __future__ import annotations

from typing import Literal, Tuple

import torch
import torch.nn as nn
import einops

from src.models.fragment.core import AutoBlockBase, InShape


# ── helpers ───────────────────────────────────────────────────────────────────

def _remove_dim(shape: InShape, spatial_dim: int) -> InShape:
    return tuple(s for i, s in enumerate(shape) if i != spatial_dim)


def _resolve_spatial_dim(dim: int, n_dims: int) -> int:
    return dim if dim >= 0 else n_dims + dim


class Permute(AutoBlockBase):
    """
    Reorder tensor dimensions.

    dims includes the batch dimension at position 0, e.g.:
        Permute(dims=(0, 1, 3, 2))  —  swap last two spatial dims
        Permute(dims=(0, 2, 1))     —  transpose a 2-D sequence

    Example
    -------
    >>> Permute(dims=(0, 1, 3, 2)).out_shape((1, 22, 1125))
    (1, 1125, 22)
    """

    def __init__(self, dims: Tuple[int, ...]) -> None:
        dims = tuple(dims)
        if not dims or dims[0] != 0:
            raise ValueError('dims[0] must be 0 (batch dimension).')
        self._dims = dims

    def out_shape(self, in_shape: InShape) -> InShape:
        return tuple(in_shape[d - 1] for d in self._dims[1:])

    def build(self, in_shape: InShape) -> nn.Module:
        dims = self._dims

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.permute(*dims)

        _M.__name__ = _M.__qualname__ = 'Permute'
        return _M()


class Select(AutoBlockBase):
    """
    Pick one index along a spatial dimension, collapsing that dimension.

    Parameters
    ----------
    dim   : spatial dimension (0-indexed, batch excluded)
    index : element to select; negative indices count from the end

    Common uses
    -----------
    Select(dim=0, index=-1)   →  last timestep:  (T, F) → (F,)
    Select(dim=0, index=0)    →  first timestep: (T, F) → (F,)
    Select(dim=2, index=0)    →  squeeze last 1: (C, T, 1) → (C, T)
    """

    def __init__(self, dim: int, index: int = -1) -> None:
        self._dim   = dim
        self._index = index

    def out_shape(self, in_shape: InShape) -> InShape:
        spatial = _resolve_spatial_dim(self._dim, len(in_shape))
        return _remove_dim(in_shape, spatial)

    def build(self, in_shape: InShape) -> nn.Module:
        tensor_dim = self._dim + 1  # +1 for batch
        index      = self._index

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.select(tensor_dim, index)

        _M.__name__ = _M.__qualname__ = 'Select'
        return _M()


class Reduce(AutoBlockBase):
    """
    Aggregate a spatial dimension, collapsing it.

    Parameters
    ----------
    dim  : spatial dimension (0-indexed, batch excluded)
    mode : 'mean' | 'max' | 'sum' | 'last' | 'first'

    Common uses
    -----------
    Reduce(dim=0, mode='mean')   →  mean pool over time: (T, F) → (F,)
    Reduce(dim=0, mode='max')    →  global max pool
    Reduce(dim=0, mode='last')   →  alias for Select(dim=0, index=-1)
    """

    _MODES = frozenset({'mean', 'max', 'sum', 'last', 'first'})

    def __init__(
        self,
        dim:  int,
        mode: Literal['mean', 'max', 'sum', 'last', 'first'] = 'mean',
    ) -> None:
        if mode not in self._MODES:
            raise ValueError(f'mode must be one of {self._MODES}, got {mode!r}')
        self._dim  = dim
        self._mode = mode

    def out_shape(self, in_shape: InShape) -> InShape:
        spatial = _resolve_spatial_dim(self._dim, len(in_shape))
        return _remove_dim(in_shape, spatial)

    def build(self, in_shape: InShape) -> nn.Module:
        spatial    = _resolve_spatial_dim(self._dim, len(in_shape))
        tensor_dim = spatial + 1  # +1 for batch
        mode       = self._mode

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if mode == 'mean':  return x.mean(dim=tensor_dim)
                if mode == 'max':   return x.max(dim=tensor_dim).values
                if mode == 'sum':   return x.sum(dim=tensor_dim)
                if mode == 'last':  return x.select(tensor_dim, -1)
                if mode == 'first': return x.select(tensor_dim, 0)

        _M.__name__ = _M.__qualname__ = 'Reduce'
        return _M()


class Reshape(AutoBlockBase):
    """
    Reshape the spatial dimensions (batch preserved).

    Use -1 in exactly one position to infer that size automatically.

    Parameters
    ----------
    shape : target spatial shape as tuple of ints, may contain one -1

    Example
    -------
    >>> Reshape(shape=(-1,)).out_shape((20, 32))
    (640,)
    >>> Reshape(shape=(4, -1)).out_shape((20, 32))
    (4, 160)
    """

    def __init__(self, shape: Tuple[int, ...]) -> None:
        shape = tuple(shape)
        if sum(1 for s in shape if s == -1) > 1:
            raise ValueError('At most one -1 allowed in Reshape.')
        self._shape = shape

    def out_shape(self, in_shape: InShape) -> InShape:
        total = 1
        for s in in_shape:
            total *= s
        pos_total = 1
        has_neg   = False
        for s in self._shape:
            if s == -1:
                has_neg = True
            else:
                pos_total *= s
        if has_neg:
            inferred = total // pos_total
            return tuple(inferred if s == -1 else s for s in self._shape)
        return self._shape

    def build(self, in_shape: InShape) -> nn.Module:
        target = self.out_shape(in_shape)

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.reshape(x.shape[0], *target)

        _M.__name__ = _M.__qualname__ = 'Reshape'
        return _M()


class EinopsRearrange(AutoBlockBase):
    """
    Merge, split, or transpose dimensions using an einops pattern string.

    The pattern uses ``b`` for batch and any letter for spatial axes.
    ``out_shape`` is computed via a dry-run so no manual shape annotation needed.

    Parameters
    ----------
    pattern      : einops rearrange pattern, e.g. ``'b c h w -> b (c h) w'``
    **axes_lengths : axis sizes for axes that only appear in the input pattern
                    (needed when splitting a dimension).

    Examples
    --------
    >>> EinopsRearrange('b c h w -> b (c h) w').out_shape((8, 22, 1125))
    (176, 1125)
    >>> EinopsRearrange('b c (h w) -> b c h w', h=5).out_shape((8, 1125))
    (8, 225)   # 1125 // 5
    """

    def __init__(self, pattern: str, **axes_lengths: int) -> None:
        self._pattern      = pattern
        self._axes_lengths = axes_lengths

    def out_shape(self, in_shape: InShape) -> InShape:
        dummy  = torch.zeros(1, *in_shape)
        result = einops.rearrange(dummy, self._pattern, **self._axes_lengths)
        return tuple(result.shape[1:])

    def build(self, in_shape: InShape) -> nn.Module:
        pattern      = self._pattern
        axes_lengths = self._axes_lengths

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return einops.rearrange(x, pattern, **axes_lengths)

        _M.__name__ = _M.__qualname__ = 'EinopsRearrange'
        return _M()


# ── EinopsReduce ─────────────────────────────────────────────────────────────

class EinopsReduce(AutoBlockBase):
    """
    Aggregate one or more dimensions in a single einops pattern.

    Unlike ``Reduce`` (which collapses exactly one spatial dimension using
    PyTorch ops), ``EinopsReduce`` can collapse multiple dimensions at once
    and supports arbitrary output axis groupings.

    Parameters
    ----------
    pattern : einops reduce pattern, e.g. ``'b c h w -> b c'``
    mode    : reduction function — ``'mean'``, ``'max'``, ``'min'``,
              ``'sum'``, ``'prod'``
    **axes_lengths : sizes for axes that must be known to parse the pattern

    Examples
    --------
    >>> EinopsReduce('b c h w -> b c', 'mean').out_shape((8, 22, 1125))
    (8, 1125)
    >>> EinopsReduce('b c t -> b', 'max').out_shape((8, 1125))
    ()
    """

    _MODES = frozenset({'mean', 'max', 'min', 'sum', 'prod'})

    def __init__(self, pattern: str, mode: str, **axes_lengths: int) -> None:
        if mode not in self._MODES:
            raise ValueError(f'mode must be one of {self._MODES}, got {mode!r}')
        self._pattern      = pattern
        self._mode         = mode
        self._axes_lengths = axes_lengths

    def out_shape(self, in_shape: InShape) -> InShape:
        dummy  = torch.zeros(1, *in_shape)
        result = einops.reduce(dummy, self._pattern, self._mode, **self._axes_lengths)
        return tuple(result.shape[1:])

    def build(self, in_shape: InShape) -> nn.Module:
        pattern      = self._pattern
        mode         = self._mode
        axes_lengths = self._axes_lengths

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return einops.reduce(x, pattern, mode, **axes_lengths)

        _M.__name__ = _M.__qualname__ = 'EinopsReduce'
        return _M()


# ── EinopsRepeat ──────────────────────────────────────────────────────────────

class EinopsRepeat(AutoBlockBase):
    """
    Tile or expand dimensions using an einops pattern string.

    Useful for broadcasting positional encodings, expanding a 1-sample
    template to a full batch, or any axis repetition that ``torch.expand``
    / ``torch.repeat`` would express awkwardly.

    Parameters
    ----------
    pattern      : einops repeat pattern, e.g. ``'b c -> b (r c)'``
    **axes_lengths : sizes for new axes introduced in the output pattern

    Examples
    --------
    >>> EinopsRepeat('b c -> b (r c)', r=3).out_shape((8, 1125))
    (3375,)
    >>> EinopsRepeat('b c t -> b c t r', r=4).out_shape((8, 1125))
    (8, 1125, 4)
    """

    def __init__(self, pattern: str, **axes_lengths: int) -> None:
        self._pattern      = pattern
        self._axes_lengths = axes_lengths

    def out_shape(self, in_shape: InShape) -> InShape:
        dummy  = torch.zeros(1, *in_shape)
        result = einops.repeat(dummy, self._pattern, **self._axes_lengths)
        return tuple(result.shape[1:])

    def build(self, in_shape: InShape) -> nn.Module:
        pattern      = self._pattern
        axes_lengths = self._axes_lengths

        class _M(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return einops.repeat(x, pattern, **axes_lengths)

        _M.__name__ = _M.__qualname__ = 'EinopsRepeat'
        return _M()


# ── TensorShapeExpr ───────────────────────────────────────────────────────────

# Alias: same as EinopsRearrange; name makes intent explicit when the pattern is
# the primary serialisable handle (e.g. coming from YAML/JSON config).
TensorShapeExpr = EinopsRearrange
