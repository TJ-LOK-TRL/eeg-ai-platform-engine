# src/models/fragment/core.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Protocol, Union, runtime_checkable

import torch
import torch.nn as nn

from src.utils.nn_inspector import InShape, infer_output_shape


# ── AutoBlock protocol ────────────────────────────────────────────────────────

@runtime_checkable
class AutoBlock(Protocol):
    """
    Interface for any block that knows its own output shape and can build itself.

    All Level-2 blocks — single layers, convolutions, transformers, chains,
    parallel branches — implement this protocol.

    Signatures
    ----------
    out_shape(in_shape) → InShape
        Return the output shape WITHOUT batch dim, given an input shape.
        Must not build the actual nn.Module (should be cheap / cached).

    build(in_shape) → nn.Module
        Construct and return the nn.Module for this block with the given
        input shape.  Called once at architecture build time.
    """

    def out_shape(self, in_shape: InShape) -> InShape: ...
    def build(self, in_shape: InShape) -> nn.Module: ...


# ── AutoBlockBase — default out_shape via dry-run ─────────────────────────────

class AutoBlockBase:
    """
    Mixin that provides out_shape() via a dry-run forward pass on build().

    Subclasses only need to implement build(in_shape).
    Results are cached per in_shape so the module is built at most once
    per distinct input shape.

    Override out_shape() directly when the shape rule is trivial (e.g.
    a block that always preserves shape can just return in_shape).
    """

    def out_shape(self, in_shape: InShape) -> InShape:
        if not hasattr(self, '_shape_cache'):
            self._shape_cache: dict = {}
        if in_shape not in self._shape_cache:
            module = self.build(in_shape)
            self._shape_cache[in_shape] = infer_output_shape(module, in_shape)
        return self._shape_cache[in_shape]

    def build(self, in_shape: InShape) -> nn.Module:
        raise NotImplementedError


# ── StepInfo — shape trace for drill-down ─────────────────────────────────────

@dataclass
class StepInfo:
    """Shape trace entry for one block in a composition."""

    name:      str
    in_shape:  InShape
    out_shape: InShape
    children:  List[StepInfo] = field(default_factory=list)

    def __str__(self) -> str:
        return '\n'.join(self._lines())

    def _lines(self, indent: int = 0) -> List[str]:
        prefix = '  ' * indent
        arrow  = f'{self.in_shape} → {self.out_shape}'
        head   = f'{prefix}{self.name}  {arrow}'
        lines  = [head]
        for child in self.children:
            lines.extend(child._lines(indent + 1))
        return lines

    def pprint(self) -> None:
        print(str(self))


def inspect(block: AutoBlock, in_shape: InShape) -> StepInfo:
    """
    Recursively inspect a block, returning the full shape trace.

    For composite blocks (Chain, Parallel) the tree is walked so every
    constituent block's in/out shapes are visible.  For leaf blocks
    (LayerBlock, custom wrappers) a single node is returned.

    Parameters
    ----------
    block    : Any AutoBlock
    in_shape : Input shape WITHOUT batch dim

    Returns
    -------
    StepInfo tree — call .pprint() for a readable drill-down.
    """
    wrapped = getattr(block, 'wrapped', None)
    if wrapped is not None:     # a wrapper that does not change the architecture: show the wrapped block
        return inspect(wrapped, in_shape)

    out      = block.out_shape(in_shape)
    children: List[StepInfo] = []

    if isinstance(block, Chain):
        s = in_shape
        for f in block.blocks:
            child = inspect(f, s)
            children.append(child)
            s = child.out_shape
    elif isinstance(block, Parallel):
        for f in block.blocks:
            children.append(inspect(f, in_shape))

    return StepInfo(name=type(block).__name__, in_shape=in_shape, out_shape=out, children=children)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _to_shape(x: Union[int, InShape]) -> InShape:
    """Normalise an int or tuple to an InShape tuple."""
    return (x,) if isinstance(x, int) else tuple(x)


def _is_zero_shape(s: InShape) -> bool:
    return all(d == 0 for d in s)


# ── Base composite module ─────────────────────────────────────────────────────

class _CompositeModule(nn.Module):
    """Common base for Chain / Parallel."""

    _factories:    List[AutoBlock]
    _built_blocks: Optional[nn.ModuleList]
    _in_shape:     InShape

    @property
    def blocks(self) -> List[AutoBlock]:
        """The list of child AutoBlock factories (not yet built nn.Modules)."""
        return self._factories

    def out_shape(self, in_shape: InShape) -> InShape:
        raise NotImplementedError

    def _build(self, in_shape: InShape) -> None:
        raise NotImplementedError

    def build(self, in_shape: InShape) -> nn.Module:
        """
        A new composite of the same blocks, built for in_shape. Used as a block, a composite
        is a recipe like any other block: every build has its own modules and weights, and
        this object's own modules (if it was built) are not shared or trained.
        """
        return self._fresh(in_shape)

    def _fresh(self, in_shape: InShape) -> '_CompositeModule':
        raise NotImplementedError

    def _ensure_built(self, in_shape: InShape) -> None:
        if self._built_blocks is None:
            self._build(in_shape)

    def rebuild(self) -> None:
        """Force rebuild — used by XChain after slot substitution."""
        self._built_blocks = None
        self._build(self._in_shape)


# ── Chain ─────────────────────────────────────────────────────────────────────

class Chain(_CompositeModule):
    """
    Sequential composition of AutoBlocks: each block's output feeds the next.

    Parameters
    ----------
    blocks   : Ordered list of AutoBlock instances.
    in_shape : Input shape WITHOUT batch dim.  Pass to trigger eager build;
               omit (default 0) for lazy build on first forward().
               A composite nested in another one is built again by its parent,
               so give in_shape only to the outermost.

    Example
    -------
    >>> model = Chain([
    ...     LayerBlock(nn.Conv1d, out_channels=32, kernel_size=3, padding=1),
    ...     LayerBlock(nn.BatchNorm1d),
    ...     LayerBlock(nn.ReLU),
    ...     LayerBlock(nn.Linear, out_features=4),
    ... ], in_shape=(22, 512))
    """

    def __init__(self, blocks: List[AutoBlock], in_shape: Union[int, InShape] = 0) -> None:
        super().__init__()
        self._factories    = list(blocks)
        self._in_shape     = _to_shape(in_shape)
        self._built_blocks = None
        if not _is_zero_shape(self._in_shape):
            self._build(self._in_shape)

    def _build(self, in_shape: InShape) -> None:
        built: List[nn.Module] = []
        shape = in_shape
        for f in self._factories:
            built.append(f.build(shape))
            shape = f.out_shape(shape)
        self._built_blocks = nn.ModuleList(built)
        self._built_blocks.train(self.training)

    def _fresh(self, in_shape: InShape) -> 'Chain':
        return Chain(self._factories, in_shape)

    def out_shape(self, in_shape: InShape) -> InShape:
        shape = in_shape
        for f in self._factories:
            shape = f.out_shape(shape)
        return shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_built(tuple(x.shape[1:]))
        for block in self._built_blocks:
            x = block(x)
        return x


# ── Parallel ──────────────────────────────────────────────────────────────────

class Parallel(_CompositeModule):
    """
    Parallel composition of AutoBlocks that share the same input.

    Parameters
    ----------
    blocks   : Branches that all receive the same input tensor.
    fuse     : 'average' (element-wise mean), 'add' (element-wise sum) or
               'concat' (along the last dim).
    in_shape : Input shape WITHOUT batch dim; omit (default 0) for lazy build.
               A composite nested in another one is built again by its parent,
               so give in_shape only to the outermost.
    """

    def __init__(
        self,
        blocks:   List[AutoBlock],
        fuse:     Literal['average', 'concat', 'add'] = 'average',
        in_shape: Union[int, InShape]                 = 0,
    ) -> None:
        super().__init__()
        self._factories    = list(blocks)
        self.fuse          = fuse
        self._in_shape     = _to_shape(in_shape)
        self._built_blocks = None
        if not _is_zero_shape(self._in_shape):
            self._build(self._in_shape)

    def _build(self, in_shape: InShape) -> None:
        self._built_blocks = nn.ModuleList([f.build(in_shape) for f in self._factories])
        self._built_blocks.train(self.training)

    def _fresh(self, in_shape: InShape) -> 'Parallel':
        return Parallel(self._factories, self.fuse, in_shape)

    def out_shape(self, in_shape: InShape) -> InShape:
        if self.fuse in ('average', 'add'):
            return self._factories[0].out_shape(in_shape)
        # concat along last dim
        shapes = [f.out_shape(in_shape) for f in self._factories]
        return (*shapes[0][:-1], sum(s[-1] for s in shapes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_built(tuple(x.shape[1:]))
        outs = [block(x) for block in self._built_blocks]
        if self.fuse == 'average':
            return torch.mean(torch.stack(outs, dim=0), dim=0)
        if self.fuse == 'add':
            out = outs[0]
            for o in outs[1:]:
                out = out + o
            return out
        return torch.cat(outs, dim=-1)


Group = Chain


# ── MergeBlock — Phase 2 protocol (multi-input / DAG) ────────────────────────

@runtime_checkable
class MergeBlock(Protocol):
    """
    Protocol for blocks that take N independent input tensors.

    Unlike AutoBlock (single input), MergeBlock accepts multiple in_shapes
    and produces one output — enabling DAG compositions where two separate
    upstream branches converge (e.g. feature-level fusion of EEG + EMG).

    Phase 2 — not yet usable inside Chain/Parallel.
    Use Merge() when the DAG compositor is implemented.
    """

    def out_shape(self, *in_shapes: InShape) -> InShape: ...
    def build(self, *in_shapes: InShape) -> nn.Module: ...


class MergeBlockBase:
    """
    Base for MergeBlock implementations.

    Subclass and implement out_shape(*in_shapes) and build(*in_shapes).
    """

    def out_shape(self, *_in_shapes: InShape) -> InShape:
        raise NotImplementedError

    def build(self, *_in_shapes: InShape) -> nn.Module:
        raise NotImplementedError


def Merge(
    _branches: List['AutoBlock'],
    _fuse: Literal['concat', 'add', 'average'] = 'concat',
) -> None:
    """
    DAG fusion node — Phase 2 (not yet implemented).

    Accepts N independent upstream branches and fuses their outputs.
    Unlike Parallel, each branch can come from a completely separate
    input stream (different modalities, skip connections, etc.).

    Raises
    ------
    NotImplementedError
        Until the DAG compositor (Phase 2) is implemented.
    """
    raise NotImplementedError(
        'Merge() is a Phase-2 feature (DAG composition). '
        'For same-input multi-path fusion use Parallel(fuse=...) instead.'
    )
