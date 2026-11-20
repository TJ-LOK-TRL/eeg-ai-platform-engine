# tests/fragment/test_core.py
"""
Tests for fragment core: Chain, Parallel, Group, Slot, XChain, XParallel.

Uses in_shape=(D,) tuples throughout — the current API.
The old in_dim=D scalar keyword was removed; these tests reflect the live API.
"""
import torch
import torch.nn as nn
import pytest

from src.models.fragment.core import (
    AutoBlock, Chain, Parallel, Group, InShape,
)
from src.models.fragment.explore import Slot, XChain, XParallel


# ── Minimal AutoBlock stubs ───────────────────────────────────────────────────

class LinearBlock:
    """AutoBlock: linear projection in_shape[-1] → out."""
    def __init__(self, out: int) -> None:
        self._out = out

    def out_shape(self, in_shape: InShape) -> InShape:
        return (self._out,)

    def build(self, in_shape: InShape) -> nn.Module:
        return nn.Linear(in_shape[-1], self._out)


class IdentityBlock:
    """AutoBlock: preserves shape."""
    def out_shape(self, in_shape: InShape) -> InShape:
        return in_shape

    def build(self, in_shape: InShape) -> nn.Module:
        return nn.Identity()


class DoubleBlock:
    """AutoBlock: doubles last dimension via cat."""
    def out_shape(self, in_shape: InShape) -> InShape:
        return (*in_shape[:-1], in_shape[-1] * 2)

    def build(self, in_shape: InShape) -> nn.Module:
        class _Double(nn.Module):
            def forward(self, x):
                return torch.cat([x, x], dim=-1)
        return _Double()


# ── Core tests ────────────────────────────────────────────────────────────────

class TestCore:
    def test_chain_build_and_forward(self):
        arch = Chain([LinearBlock(32), LinearBlock(16)], in_shape=(64,))
        assert isinstance(arch, Chain)
        assert arch._built_blocks is not None
        out = arch(torch.randn(2, 64))
        assert out.shape == (2, 16)

    def test_chain_out_shape(self):
        arch = Chain([LinearBlock(32), LinearBlock(8)], in_shape=(64,))
        assert arch.out_shape((64,)) == (8,)

    def test_chain_lazy_build(self):
        arch = Chain([LinearBlock(32), LinearBlock(16)])   # no in_shape → lazy
        assert arch._built_blocks is None
        out = arch(torch.randn(2, 64))
        assert out.shape == (2, 16)
        assert arch._built_blocks is not None

    def test_parallel_concat(self):
        arch = Parallel([LinearBlock(32), LinearBlock(32)], fuse='concat', in_shape=(64,))
        out = arch(torch.randn(2, 64))
        assert out.shape == (2, 64)   # 32 + 32

    def test_parallel_average(self):
        arch = Parallel([LinearBlock(32), LinearBlock(32)], fuse='average', in_shape=(64,))
        out = arch(torch.randn(2, 64))
        assert out.shape == (2, 32)

    def test_parallel_out_shape_concat(self):
        arch = Parallel([LinearBlock(32), LinearBlock(32)], fuse='concat', in_shape=(64,))
        assert arch.out_shape((64,)) == (64,)

    def test_parallel_out_shape_average(self):
        arch = Parallel([LinearBlock(32), LinearBlock(32)], fuse='average', in_shape=(64,))
        assert arch.out_shape((64,)) == (32,)

    def test_group_is_chain(self):
        arch = Group([LinearBlock(16), LinearBlock(8)], in_shape=(32,))
        assert isinstance(arch, Chain)
        out = arch(torch.randn(2, 32))
        assert out.shape == (2, 8)

    def test_nested_chain_in_parallel(self):
        arch = Parallel([
            Chain([LinearBlock(32), LinearBlock(16)], in_shape=(64,)),
            Chain([LinearBlock(32), LinearBlock(16)], in_shape=(64,)),
        ], fuse='average', in_shape=(64,))
        out = arch(torch.randn(2, 64))
        assert out.shape == (2, 16)

    def test_nested_parallel_in_chain(self):
        arch = Chain([
            LinearBlock(64),
            Parallel([LinearBlock(32), LinearBlock(32)], fuse='concat'),
            LinearBlock(8),
        ], in_shape=(64,))
        out = arch(torch.randn(2, 64))
        assert out.shape == (2, 8)

    def test_parameters_non_empty(self):
        arch = Chain([LinearBlock(32), LinearBlock(16)], in_shape=(64,))
        assert len(list(arch.parameters())) > 0


# ── Explore tests ─────────────────────────────────────────────────────────────

class TestExplore:
    def test_slot_requires_two_variants(self):
        with pytest.raises(ValueError):
            Slot(LinearBlock(32))

    def test_xchain_no_slots(self):
        results = list(XChain([LinearBlock(32), LinearBlock(16)], in_shape=(64,)))
        assert len(results) == 1
        name, arch = results[0]
        assert isinstance(arch, Chain)
        assert arch(torch.randn(2, 64)).shape == (2, 16)

    def test_xchain_one_slot_two_variants(self):
        results = list(XChain([
            Slot(LinearBlock(32), LinearBlock(64)),
            LinearBlock(8),
        ], in_shape=(16,)))
        assert len(results) == 2
        for name, arch in results:
            assert isinstance(arch, Chain)
            assert arch(torch.randn(2, 16)).shape == (2, 8)

    def test_xchain_two_slots_cartesian(self):
        results = list(XChain([
            Slot(LinearBlock(32), LinearBlock(64)),
            Slot(IdentityBlock(), LinearBlock(16)),
        ], in_shape=(8,)))
        assert len(results) == 4   # 2 × 2

    def test_xchain_names(self):
        results = list(XChain([
            Slot(LinearBlock(32), IdentityBlock()),
        ], in_shape=(16,)))
        names = [n for n, _ in results]
        assert 'LinearBlock'   in names[0]
        assert 'IdentityBlock' in names[1]

    def test_xchain_parameters_non_empty(self):
        for _, arch in XChain([
            Slot(LinearBlock(32), LinearBlock(64)),
            LinearBlock(8),
        ], in_shape=(16,)):
            assert len(list(arch.parameters())) > 0

    def test_xparallel_slots(self):
        results = list(XParallel([
            Slot(LinearBlock(32), LinearBlock(32)),
            Slot(LinearBlock(32), LinearBlock(32)),
        ], fuse='average', in_shape=(64,)))
        assert len(results) == 4
        for _, arch in results:
            assert arch(torch.randn(2, 64)).shape == (2, 32)

    def test_nested_xchain_in_xparallel(self):
        results = list(XParallel([
            XChain([Slot(LinearBlock(32), LinearBlock(32)), LinearBlock(16)]),
            XChain([Slot(LinearBlock(32), LinearBlock(32)), LinearBlock(16)]),
        ], fuse='average', in_shape=(64,)))
        assert len(results) == 4
        for _, arch in results:
            assert arch(torch.randn(2, 64)).shape == (2, 16)

    def test_nested_xparallel_in_xchain(self):
        results = list(XChain([
            LinearBlock(64),
            XParallel([
                Slot(LinearBlock(32), LinearBlock(32)),  # both out=32
                LinearBlock(32),
            ], fuse='concat'),                           # out=64
            LinearBlock(8),
        ], in_shape=(64,)))
        assert len(results) == 2
        for _, arch in results:
            assert arch(torch.randn(2, 64)).shape == (2, 8)
