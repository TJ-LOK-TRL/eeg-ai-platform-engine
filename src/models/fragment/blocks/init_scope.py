# src/models/fragment/blocks/init_scope.py
"""
InitScope: a default weight initialisation for the layers one block builds.

    InitScope(block=AutoConvBlock(...), init='kaiming_uniform')

builds the wrapped block and applies the init to every layer it built whose weight
has 2 or more dimensions (convs, linear, embeddings; not normalisation layers), bias
set to 0, skipping layers that already have an init of their own. It returns the
wrapped block's own module: the module tree and the parameter names do not change.

Every layer initialised here is marked as having its init, so an InitScope nested
inside another one wins over the outer one (the inner one is built first).

Random numbers: the init runs right after the wrapped block is built, before any later
block is built, so adding an InitScope changes the random weights of everything built
after it. The result is still the same for the same seed.
"""
from __future__ import annotations

import torch.nn as nn

from src.models.fragment.blocks.primitive import InitSpec, apply_default_init, resolve_init
from src.models.fragment.core import AutoBlock, InShape


class InitScope:
    """
    Parameters
    ----------
    block : the AutoBlock whose layers get the init
    init  : torch.nn.init function name ('xavier_uniform') or {name: {kwargs}}
    """

    def __init__(self, block: AutoBlock, init: InitSpec) -> None:
        resolve_init(init)
        self.block = block
        self.init  = init

    @property
    def wrapped(self) -> AutoBlock:
        """The block this one only wraps, without changing the architecture."""
        return self.block

    def out_shape(self, in_shape: InShape) -> InShape:
        return self.block.out_shape(in_shape)

    def build(self, in_shape: InShape) -> nn.Module:
        module = self.block.build(in_shape)
        apply_default_init(module, self.init)
        return module

    def __repr__(self) -> str:
        return f'InitScope({self.block!r}, init={self.init!r})'
