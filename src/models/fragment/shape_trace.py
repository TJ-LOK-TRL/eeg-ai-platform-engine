# src/models/fragment/shape_trace.py
"""
Shape trace of block specs: checks, on CPU and without data, that the blocks
of a FragmentModel spec fit together for an input shape, and points at the
spec path of the first block that does not.

    plans = block_plans(spec['FragmentModel']['blocks'], path='model.FragmentModel.blocks')
    out   = trace_blocks(plans, arch_context(specs), (specs.n_channels, specs.n_times),
                         specs.n_classes, issues, path='model.FragmentModel.blocks')

Each block is built and its output shape inferred in order, as Chain does.
The blocks inside a composite (Chain, Parallel, InitScope) are
traced first, so a failure points at the block inside it. Then the whole chain runs a dummy forward pass, and
its output must be (n_classes,) when n_classes is given.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.data.data_specs import DataSpecs
from src.models.fragment.core import AutoBlock, Chain, InShape
from src.registry.object_builder import ObjectBuilder, resolve_class
from src.registry.object_checker import IssueCollector, is_class_spec, join_path

# '$' variables a block spec may reference (filled from DataSpecs).
CONTEXT_KEYS: Tuple[str, ...] = ('n_classes', 'n_channels', 'n_times', 'sfreq')



def arch_context(specs: DataSpecs) -> Dict[str, Any]:
    """The '$' variables a block spec can use (CONTEXT_KEYS), taken from the data specs."""
    return {key: getattr(specs, key) for key in CONTEXT_KEYS}


@dataclass
class BlockPlan:
    """
    One block spec and where it is written. A composite's inner blocks are its
    branches: one block per branch for Parallel (fuse joins them),
    a single list with fuse None for Chain and InitScope.
    """
    path:     str                                                    # path of the block's class key
    spec:     Dict[str, Any]                                         # ObjectBuilder spec of the block
    branches: List[List['BlockPlan']] = field(default_factory=list)
    fuse:     Optional[str]           = None


def _default_fuse(class_name: str) -> Optional[str]:
    try:
        default = inspect.signature(resolve_class(class_name)).parameters['fuse'].default
    except (TypeError, KeyError, ValueError):
        return None
    return None if default is inspect.Parameter.empty else default


def _plan(item: Dict[str, Any], path: str) -> BlockPlan:
    """The plan of one block spec written at path (the class key is appended)."""
    key  = str(next(iter(item)))
    args = item[key] or {}
    plan = BlockPlan(path=join_path(path, key), spec=item)
    name = key.rsplit('.', 1)[-1]
    if name == 'Parallel' and isinstance(args.get('blocks'), list):
        plan.fuse     = args.get('fuse', _default_fuse(key))
        plan.branches = [[p] for p in block_plans(args['blocks'], join_path(plan.path, 'blocks'))]
    elif name == 'Chain' and isinstance(args.get('blocks'), list):
        plan.branches = [block_plans(args['blocks'], join_path(plan.path, 'blocks'))]
    elif name == 'InitScope' and is_class_spec(args.get('block')):
        plan.branches = [[_plan(args['block'], join_path(plan.path, 'block'))]]
    return plan


def block_plans(blocks: List[Any], path: str) -> List[BlockPlan]:
    """One plan per block spec in blocks (path: where the list is written); non-spec items are skipped."""
    return [_plan(item, join_path(path, i)) for i, item in enumerate(blocks) if is_class_spec(item)]


def trace_blocks(
    plans:     List[BlockPlan],
    context:   Dict[str, Any],
    in_shape:  InShape,
    n_classes: Optional[int],
    issues:    IssueCollector,
    path:      str,
) -> Optional[InShape]:
    """The chain's output shape, or None after reporting the first problem (path: where the list is written)."""
    blocks = _build_each(plans, context, issues)
    if blocks is None:
        return None
    if _trace(plans, blocks, in_shape, context, issues) is None:
        return None

    try:
        chain = Chain(blocks, in_shape=in_shape)
        chain.eval()
        with torch.no_grad():
            out = chain(torch.zeros(2, *in_shape))
    except Exception as e:  # noqa: BLE001 - any failure is a shape problem here
        issues.error(path, 'shape_mismatch', f'The architecture fails on an input of shape {in_shape}: {e}')
        return None
    out_shape = tuple(out.shape[1:])

    if n_classes is not None and out_shape != (n_classes,):
        last = plans[-1].path if plans else path
        issues.error(last, 'shape_mismatch',
                     f'The architecture outputs shape {out_shape} but the data has {n_classes} classes: '
                     f'the last block must output ({n_classes},).')
        return None
    return out_shape


def _build_each(plans: List[BlockPlan], context: Dict[str, Any], issues: IssueCollector) -> Optional[List[AutoBlock]]:
    """Each block built on its own, reporting the block whose constructor fails."""
    builder = ObjectBuilder(context=context)
    blocks: List[AutoBlock] = []
    for plan in plans:
        # branches first, so a failure points at the block inside the branch
        if any(_build_each(branch, context, issues) is None for branch in plan.branches):
            return None
        try:
            blocks.append(builder.build(plan.spec))
        except Exception as e:  # noqa: BLE001
            issues.error(plan.path, 'invalid_value', f'This block cannot be created: {e}')
            return None
    return blocks


def _trace(
    plans:    List[BlockPlan],
    blocks:   List[AutoBlock],
    in_shape: InShape,
    context:  Dict[str, Any],
    issues:   IssueCollector,
) -> Optional[InShape]:
    shape = in_shape
    for plan, block in zip(plans, blocks):
        if plan.branches and _trace_inner(plan, shape, context, issues) is None:
            return None
        try:
            block.build(shape)
            shape = tuple(block.out_shape(shape))
        except Exception as e:  # noqa: BLE001
            issues.error(plan.path, 'shape_mismatch', f'This block does not accept an input of shape {shape}: {e}')
            return None
    return shape


def _trace_inner(plan: BlockPlan, shape: InShape, context: Dict[str, Any], issues: IssueCollector) -> Optional[InShape]:
    """A composite's inner blocks traced from its input shape; then the branch outputs must fit fuse."""
    outs: List[InShape] = []
    for branch in plan.branches:
        branch_blocks = _build_each(branch, context, issues)
        if branch_blocks is None:
            return None
        out = _trace(branch, branch_blocks, shape, context, issues)
        if out is None:
            return None
        outs.append(out)
    if plan.fuse is None:
        return outs[0] if outs else shape
    if plan.fuse in ('add', 'average') and len(set(outs)) > 1:
        issues.error(plan.path, 'shape_mismatch', f'fuse: {plan.fuse} needs every branch to output the same shape, got {outs}.')
        return None
    if plan.fuse not in ('add', 'average') and len({o[:-1] for o in outs}) > 1:
        issues.error(plan.path, 'shape_mismatch', f'fuse: concat needs branch outputs that differ only in the last axis, got {outs}.')
        return None
    return outs[0] if outs else shape
