# src/models/fragment/explore.py
from __future__ import annotations

import copy
from itertools import product
from typing import Dict, List, Tuple, Union

from src.models.fragment.core import (
    AutoBlock, Chain, Parallel, InShape, _to_shape,
)


# ── Slot ──────────────────────────────────────────────────────────────────────

class Slot:
    """Placeholder in an XChain/XParallel template; replaced during expansion."""

    def __init__(self, *variants: AutoBlock) -> None:
        if len(variants) < 2:
            raise ValueError('Slot requires at least 2 variants.')
        self._variants: List[AutoBlock] = list(variants)

    @property
    def variants(self) -> List[AutoBlock]:
        return self._variants


# ── Template nodes ────────────────────────────────────────────────────────────

_TemplateNode = Union[AutoBlock, Slot, 'XChain', 'XParallel']


class XChain:
    """
    Template for a Chain that contains Slot placeholders.

    Iterating over an XChain expands every combination of Slot variants
    into a concrete (name, Chain) pair.
    """

    def __init__(
        self,
        blocks:   List[_TemplateNode],
        in_shape: Union[int, InShape] = 0,
    ) -> None:
        self._blocks   = blocks
        self._in_shape = _to_shape(in_shape)

    def __iter__(self):
        return iter(self._expand())

    def _expand(self) -> List[Tuple[str, Chain]]:
        slots = _collect_slots(self._blocks)

        if not slots:
            return [('arch', _build_template(self, in_shape=self._in_shape))]

        results: List[Tuple[str, Chain]] = []
        for combo in product(*[s.variants for s in slots]):
            fresh       = copy.deepcopy(self)
            fresh_slots = _collect_slots(fresh._blocks)
            mapping: Dict[int, AutoBlock] = {
                id(s): copy.deepcopy(v)
                for s, v in zip(fresh_slots, combo)
            }
            fresh._blocks = _substitute(fresh._blocks, mapping)
            arch  = _build_template(fresh, in_shape=fresh._in_shape)
            name  = ' | '.join(type(v).__name__ for v in combo)
            results.append((name, arch))

        return results


class XParallel:
    """Template for a Parallel that contains Slot placeholders."""

    def __init__(
        self,
        blocks:   List[_TemplateNode],
        fuse:     str = 'average',
        in_shape: Union[int, InShape] = 0,
    ) -> None:
        self._blocks   = blocks
        self._in_shape = _to_shape(in_shape)
        self.fuse      = fuse

    def __iter__(self):
        return iter(self._expand())

    def _expand(self) -> List[Tuple[str, Parallel]]:
        slots = _collect_slots(self._blocks)

        if not slots:
            return [('arch', _build_template(self, in_shape=self._in_shape))]

        results: List[Tuple[str, Parallel]] = []
        for combo in product(*[s.variants for s in slots]):
            fresh       = copy.deepcopy(self)
            fresh_slots = _collect_slots(fresh._blocks)
            mapping: Dict[int, AutoBlock] = {
                id(s): copy.deepcopy(v)
                for s, v in zip(fresh_slots, combo)
            }
            fresh._blocks = _substitute(fresh._blocks, mapping)
            arch  = _build_template(fresh, in_shape=fresh._in_shape)
            name  = ' | '.join(type(v).__name__ for v in combo)
            results.append((name, arch))

        return results


XGroup = XChain


# ── Tree helpers ──────────────────────────────────────────────────────────────

def _collect_slots(blocks: List[_TemplateNode]) -> List[Slot]:
    result: List[Slot] = []
    for b in blocks:
        if isinstance(b, Slot):
            result.append(b)
        elif isinstance(b, (XChain, XParallel)):
            result.extend(_collect_slots(b._blocks))
    return result


def _substitute(
    blocks:  List[_TemplateNode],
    mapping: Dict[int, AutoBlock],
) -> List[_TemplateNode]:
    result: List[_TemplateNode] = []
    for b in blocks:
        if isinstance(b, Slot):
            result.append(mapping[id(b)])
        elif isinstance(b, (XChain, XParallel)):
            new         = copy.copy(b)
            new._blocks = _substitute(b._blocks, mapping)
            result.append(new)
        else:
            result.append(b)
    return result


def _build_template(
    template: Union[XChain, XParallel, AutoBlock],
    in_shape: InShape = (0,),
    root:     bool    = True,
) -> Union[Chain, Parallel, AutoBlock]:
    # Only the root is built; nested composites stay lazy and the root builds each of them once.
    if isinstance(template, XChain):
        shape      = template._in_shape if not all(s == 0 for s in template._in_shape) else in_shape
        root_shape = shape
        resolved: List[AutoBlock] = []
        for b in template._blocks:
            built = _build_template(b, in_shape=shape, root=False)
            resolved.append(built)
            shape = built.out_shape(shape)
        return Chain(resolved, in_shape=root_shape if root else 0)

    if isinstance(template, XParallel):
        shape    = template._in_shape if not all(s == 0 for s in template._in_shape) else in_shape
        resolved = [_build_template(b, in_shape=shape, root=False) for b in template._blocks]
        return Parallel(resolved, fuse=template.fuse, in_shape=shape if root else 0)

    return template     # AutoBlock leaf — pass through
